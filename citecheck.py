"""Citation accuracy: does each cited sentence's sources support it? (DEVLOG §62)

    uv run citecheck.py eval/runs/NAME.json --save eval/runs/NAME.cites.json
    uv run citecheck.py --calibrate          # agreement with eval/citation-labels.jsonl

For every answer sentence with [n] citations, the model (temperature 0, no
reasoning) sees the sentence and ONLY the sources it cites. It must quote the
supporting passage, which code checks really is in those sources (judge.py's
quote_in), and give a verdict. Sentences citing several sources are also
checked against each source alone: the 9B model often fails to combine
excerpts, so a sentence counts as supported if the combination or any single
cited source supports it (calibration: kappa 0.38 -> 0.43).

The checker is a coarse signal (like the judge, §43): it calls ~15 % of good
citations unsupported. The summary therefore also gives a corrected estimate
from its calibration (sensitivity / specificity against the hand labels,
Rogan-Gladen): true share = (observed + specificity - 1) / (sensitivity +
specificity - 1).
"""
import argparse
import json
import re
import sys
from pathlib import Path

from config import HERE, Progress, add_logging_args, setup_logging

LABELS = HERE / "eval" / "citation-labels.jsonl"
CALIBRATION = HERE / "eval" / "citecheck-calibration.json"

PROMPT = """You check one sentence from an answer about the game Terraria against the wiki excerpts it cites.

Judge only against these excerpts, not your own knowledge. Ignore wording, formatting and citation numbers.
Fill in, in this order:
- "quote": the passage from the excerpts that supports the sentence, copied word for word. Empty if none does.
- "missing": every detail of the sentence (name, number, condition, place) that the excerpts don't state, or state differently. "none" if the excerpts state everything.
- "verdict": "supported" (the excerpts state the whole sentence), "partial" (they state part of it; a detail is missing or different), "not supported" (they don't state it, or say something else), or "about the sources" (the sentence only talks about the sources or the answer itself, such as "All values are taken from source [1]", and makes no claim about the game)."""
VERDICTS = ["supported", "partial", "not supported", "about the sources"]
SCHEMA = {"type": "object", "properties": {"quote": {"type": "string"}, "missing": {"type": "string"},
          "verdict": {"type": "string", "enum": VERDICTS}}, "required": ["quote", "missing", "verdict"]}


def cited_sentences(answer, count):
    """(sentence, [cited numbers]) for each sentence or list item that cites
    valid sources and has some words in it."""
    out = []
    for line in re.split(r"\n+", answer):
        for s in re.split(r"(?<=[.!?])\s+", line):
            cites = sorted({int(c) for c in re.findall(r"\[(\d+)\]", s)})
            words = re.findall(r"[A-Za-z]{3,}", re.sub(r"\[\d+\]", "", s))
            if cites and len(words) >= 4 and all(1 <= c <= count for c in cites):
                out.append((s.strip(), cites))
    return out


def check(client, model, sentence, sources):
    """One verdict for a sentence against the given sources."""
    from llm import thinking_options
    from pipeline import format_sources
    from judge import RETRY_TEMPERATURE, quote_in
    user = f"Excerpts:\n\n{format_sources(sources)}\n\nSentence to check:\n{re.sub(r'\[\d+\]', '', sentence).strip()}"
    request = dict(model=model, max_tokens=1024, extra_body=thinking_options(False) or None,
                   messages=[{"role": "system", "content": PROMPT}, {"role": "user", "content": user}],
                   response_format={"type": "json_schema", "json_schema": {"name": "check", "schema": SCHEMA}})
    v = None
    # like judge.py (§39): a verdict cut off at the cap (the model looping) is
    # retried once with a little randomness (fixed seed, so it repeats)
    for extra in ({}, {"temperature": RETRY_TEMPERATURE, "seed": 0}):
        r = client.chat.completions.create(**request, **extra)
        try:
            if r.choices[0].finish_reason != "length":
                v = json.loads(r.choices[0].message.content)
                break
        except ValueError:
            pass
    if v is None:
        return {"quote": "", "missing": "", "verdict": "error", "quote_found": False, "ok": False}
    v["quote_found"] = bool(v["quote"].strip()) and quote_in(v["quote"], sources)
    v["ok"] = v["verdict"] == "supported" and v["quote_found"]
    return v


def check_sentence(client, model, sentence, cites, sources):
    """The combined check, plus one per cited source when there are several.
    status: "supported", "unsupported", "n/a" (about the sources) or "error"
    (no valid verdict even after the retry; left out of the counts)."""
    combined = check(client, model, sentence, [sources[c - 1] for c in cites])
    if combined["verdict"] == "about the sources":
        return {"status": "n/a", "combined": combined, "per_source": []}
    if combined["verdict"] == "error":
        return {"status": "error", "combined": combined, "per_source": []}
    per_source = []
    if not combined["ok"] and len(cites) > 1:
        per_source = [{"cite": c, **check(client, model, sentence, [sources[c - 1]])} for c in cites]
    ok = combined["ok"] or any(v["ok"] for v in per_source)
    return {"status": "supported" if ok else "unsupported", "combined": combined, "per_source": per_source}


def corrected_share(observed, sensitivity, specificity):
    """Rogan-Gladen: the true share of supported citations, given the share the
    checker calls supported and its sensitivity (calls a good one good) and
    specificity (calls a bad one bad). Clipped to [0, 1]; None if the checker
    is no better than chance."""
    denom = sensitivity + specificity - 1
    if denom <= 0:
        return None
    return min(1.0, max(0.0, (observed + specificity - 1) / denom))


def open_client():
    from llm import make_client, pick_model
    client = make_client()
    return client, pick_model(client, think=False)


def calibrate():
    from judge import cohen_kappa, load_sources
    from search import open_collection
    client, model = open_client()
    labels = [json.loads(l) for l in LABELS.open(encoding="utf-8")]
    runs, col, pairs = {}, open_collection(), []
    progress = Progress(len(labels))
    for l in labels:
        if l["run"] not in runs:
            runs[l["run"]] = {r["id"]: r for r in json.loads((HERE / "eval" / "runs" / f"{l['run']}.json").read_text())["rows"]}
        sources = load_sources(col, runs[l["run"]][l["id"]]["retrieved"])
        v = check_sentence(client, model, l["sentence"], l["cites"], sources)
        pairs.append((l, v))
        print(f"{progress.step()} label {l['label']:<9} check {v['status']:<11} {l['id']}", flush=True)
    scored = [(l, v) for l, v in pairs if l["label"] != "n/a"]
    good = [v["status"] == "supported" for l, v in scored if l["label"] == "supported"]
    bad = [v["status"] != "supported" for l, v in scored if l["label"] != "supported"]
    lab = [l["label"] == "supported" for l, _ in scored]
    got = [v["status"] == "supported" for _, v in scored]
    result = {"model": model, "labels": len(scored), "kappa": cohen_kappa(lab, got),
              "sensitivity": sum(good) / len(good), "specificity": sum(bad) / len(bad),
              "good": len(good), "bad": len(bad),
              "n/a labels called n/a": sum(v["status"] == "n/a" for l, v in pairs if l["label"] == "n/a"),
              "n/a labels": sum(l["label"] == "n/a" for l, _ in pairs),
              "good called n/a": sum(v["status"] == "n/a" for l, v in scored)}
    CALIBRATION.write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


def progress_line(progress, qid, status, sentence):
    """eval.py's "[ n/N pct ~eta] ok|BAD <id>" line (the Eval runs view reads
    only that), then the verdict and the sentence."""
    mark = "ok " if status in ("supported", "about the sources") else "BAD"
    return f"{progress.step()} {mark} {qid:<26} {status:<17} {sentence[:60]}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path, nargs="?", help="a results file saved by eval.py --answers --save")
    ap.add_argument("--save", type=Path, help="write the verdicts here")
    ap.add_argument("--calibrate", action="store_true", help="agreement with eval/citation-labels.jsonl")
    add_logging_args(ap)
    args = ap.parse_args()
    setup_logging(args)
    if args.calibrate:
        return calibrate()
    if not args.run:
        sys.exit("give a run file, or --calibrate")
    from judge import load_sources
    from search import open_collection
    client, model = open_client()
    col = open_collection()
    rows = [r for r in json.loads(args.run.read_text())["rows"] if r.get("answer") and r.get("answerable", True)]
    todo = [(r, s, c) for r in rows for s, c in cited_sentences(r["answer"], len(r["retrieved"]))]
    # each verdict is appended here as it comes, so a re-run resumes
    partial = Path(str(args.save or args.run.with_suffix(".cites.json")) + ".partial.jsonl")
    done = {}
    if partial.exists():
        for line in partial.open(encoding="utf-8"):
            o = json.loads(line)
            done[(o["id"], o["sentence"])] = o
    progress = Progress(len(todo))
    out, sources = [], {}
    with partial.open("a", encoding="utf-8") as log_file:
        for r, sentence, cites in todo:
            if (r["id"], sentence) in done:  # resumed: printed too, so a log viewer sees the whole run
                v = done[(r["id"], sentence)]
                out.append(v)
                print(progress_line(progress, r["id"], v["status"], sentence), flush=True)
                continue
            if r["id"] not in sources:
                sources = {r["id"]: load_sources(col, r["retrieved"])}
            v = check_sentence(client, model, sentence, cites, sources[r["id"]])
            o = {"id": r["id"], "category": r["category"], "sentence": sentence, "cites": cites, **v}
            out.append(o)
            log_file.write(json.dumps(o, ensure_ascii=False) + "\n")
            log_file.flush()
            print(progress_line(progress, r["id"], v["status"], sentence), flush=True)
    counted = [o for o in out if o["status"] in ("supported", "unsupported")]
    observed = sum(o["status"] == "supported" for o in counted) / len(counted)
    summary = {"run": args.run.name, "model": model, "answers": len(rows), "cited_sentences": len(out),
               "about_the_sources": sum(o["status"] == "n/a" for o in out), "errors": sum(o["status"] == "error" for o in out),
               "checked": len(counted), "supported_raw": observed}
    if CALIBRATION.exists():
        cal = json.loads(CALIBRATION.read_text())
        summary.update({"calibration": {k: cal[k] for k in ("kappa", "sensitivity", "specificity", "good", "bad")},
                        "supported_corrected": corrected_share(observed, cal["sensitivity"], cal["specificity"])})
    print(json.dumps(summary, indent=1))
    if args.save:
        args.save.write_text(json.dumps({"summary": summary, "sentences": out}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
