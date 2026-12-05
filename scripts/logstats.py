"""A per-day summary of the structured logs (obs.py, DEVLOG F.28 / §107), for
people and agents.

  uv run scripts/logstats.py [LOG_DIR] [--days N] [--json]

LOG_DIR defaults to RAG_LOG_DIR. Reads the current and rotated files of the
metrics, usage and security streams. Per UTC day: requests and errors,
answers with p50/p90 time to first token and duration, not-found rate,
fallbacks, cancelled answers, feedback, model calls, tokens and cost, and
refusals by kind. No personal data is read or printed.
"""
import argparse
import collections
import json
import os
import statistics
import sys
from pathlib import Path


def lines(directory, stream):
    for path in sorted(Path(directory).glob(f"{stream}.jsonl*")):
        with path.open(encoding="utf-8") as f:
            for line in f:
                try:
                    yield json.loads(line)
                except ValueError:
                    continue


def pct(values, p):
    if not values:
        return None
    values = sorted(values)
    return round(values[min(len(values) - 1, int(p * len(values)))], 2)


def summarize(directory):
    days = collections.defaultdict(lambda: collections.defaultdict(list))
    for e in lines(directory, "metrics"):
        days[e["ts"][:10]][e["event"]].append(e)
    for e in lines(directory, "usage"):
        days[e["ts"][:10]]["llm_call"].append(e)
    for e in lines(directory, "security"):
        days[e["ts"][:10]]["security"].append(e)
    out = {}
    for day, ev in sorted(days.items()):
        http, answers, calls = ev["http"], ev["answer"], ev["llm_call"]
        feedback = collections.Counter(f["rating"] for f in ev["feedback"])
        costs = [c["cost_usd"] for c in calls if c.get("cost_usd") is not None]
        out[day] = {
            "requests": len(http),
            "errors_5xx": sum(1 for h in http if (h.get("status") or 0) >= 500),
            "refused_4xx": sum(1 for h in http if 400 <= (h.get("status") or 0) < 500),
            "answers": len(answers),
            "first_token_s_p50": pct([a["first_token_s"] for a in answers if a.get("first_token_s")], .5),
            "first_token_s_p90": pct([a["first_token_s"] for a in answers if a.get("first_token_s")], .9),
            "duration_s_p50": pct([a["duration_s"] for a in answers], .5),
            "duration_s_p90": pct([a["duration_s"] for a in answers], .9),
            "not_found_rate": round(sum(a["status"] == "not_found" for a in answers) / len(answers), 3) if answers else None,
            "searches_mean": round(statistics.mean(len(a["steps"]) for a in answers), 2) if answers else None,
            "fallback_retries": sum(1 for a in answers if a.get("retried_without_reasoning")),
            "cut_off": sum(1 for a in answers if a.get("cut_off")),
            "cancelled": len(ev["answer_cancelled"]),
            "feedback_up": feedback["up"], "feedback_down": feedback["down"],
            "llm_calls": len(calls),
            "tokens_in": sum(c.get("gen_ai.usage.input_tokens") or 0 for c in calls),
            "tokens_out": sum(c.get("gen_ai.usage.output_tokens") or 0 for c in calls),
            "tokens_reasoning": sum(c.get("rag.usage.reasoning_tokens") or 0 for c in calls),
            "cost_usd": round(sum(costs), 4) if costs else None,
            "cost_per_answer_usd": round(sum(costs) / len(answers), 5) if costs and answers else None,
            "refusals": dict(collections.Counter(s["event"] for s in ev["security"])),
            "mcp_tool_calls": dict(collections.Counter(t["tool"] for t in ev["mcp_tool"])),
            "mcp_misses": dict(collections.Counter(t["tool"] for t in ev["mcp_tool"] if t["result"] == "miss")),
        }
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("directory", nargs="?", default=os.environ.get("RAG_LOG_DIR"))
    ap.add_argument("--days", type=int, default=7, help="the last N days (default 7)")
    ap.add_argument("--json", action="store_true", help="machine-readable output")
    args = ap.parse_args()
    if not args.directory or not Path(args.directory).is_dir():
        sys.exit("no log directory: give one or set RAG_LOG_DIR")
    summary = dict(list(summarize(args.directory).items())[-args.days:])
    if args.json:
        print(json.dumps(summary, indent=1))
        return
    for day, s in summary.items():
        print(f"{day}  requests {s['requests']} (5xx {s['errors_5xx']}, 4xx {s['refused_4xx']})  "
              f"answers {s['answers']}  first token p50/p90 {s['first_token_s_p50']}/{s['first_token_s_p90']} s  "
              f"total p50/p90 {s['duration_s_p50']}/{s['duration_s_p90']} s")
        print(f"            not found {s['not_found_rate']}  searches {s['searches_mean']}  "
              f"fallbacks {s['fallback_retries']}  cut off {s['cut_off']}  cancelled {s['cancelled']}  "
              f"feedback +{s['feedback_up']}/-{s['feedback_down']}")
        print(f"            model calls {s['llm_calls']}  tokens {s['tokens_in']} in / {s['tokens_out']} out "
              f"({s['tokens_reasoning']} reasoning)  cost ${s['cost_usd']}  per answer ${s['cost_per_answer_usd']}")
        if s["refusals"]:
            print(f"            refusals {s['refusals']}")
        if s["mcp_tool_calls"]:
            print(f"            MCP tool calls {s['mcp_tool_calls']}  misses {s['mcp_misses']}")


if __name__ == "__main__":
    main()
