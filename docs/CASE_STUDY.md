# terraria-rag: a measured RAG system over the Terraria Wiki

*As of 2026-11-22*

## Summary

A RAG system that answers Terraria questions from the Terraria Wiki with a local 9B model, and a measurement setup that tells me which changes actually help. On a 141-question golden set it finds the right wiki page 98% of the time, 79% of answers are judged fully faithful to their sources, 94% answer the question fully, and at least ~88% of citations are supported by the source they point to.

| Measure (baseline `defaults-v4`, agent mode) | Value |
| --- | --- |
| Questions in the golden set | 141 (9 out of scope) |
| Right wiki page in the top 8 | 98% |
| Expected facts present in the answer | 96% |
| Judged faithful / fully answered | 79% / 94% |
| Citations supported by their cited source | ≥ ~88% |
| Out-of-scope questions refused | 9 of 9 |
| Full eval run (141 questions) | 83 min in agent mode (61 min one-shot) |

The main lesson: most of the gains came from fixing data the model misread, and about half of what I tried didn't help. Both are documented below with numbers.

**Try it:** with Ollama running, `uv run ask.py "What does King Slime drop?" --show-sources`, or start the API and dashboard with `docker compose up --build` (setup in the [README](../README.md)).

## Problem and constraints

Answer player questions ("What does King Slime drop in Expert Mode?", "What should I do after beating Skeletron?") using only the Terraria Wiki, with a citation for every fact and an honest "not in the wiki" when it isn't there.

- **Local only:** Qwen3.5-9B (Q4_K_M) on Ollama, on an AMD RX 6950 XT (16 GB, Vulkan). No cloud APIs, so every speed and quality gain had to come from the pipeline, not a bigger model.
- **Corpus:** 4,107 wiki pages, downloaded once at 1 request per second and kept as HTML so everything downstream can be rebuilt offline.
- **Measured, not guessed:** every change is compared against a baseline on the same questions. Runs are deterministic at a fixed seed, so only questions whose input changed need re-running.

## Architecture

![Answers come from wiki chunks plus parsed facts, on one local model](architecture.png)

The wiki is processed once into chunks, a hybrid index and parsed infobox facts. Each question gets fact sources first and wiki chunks after; the same pipeline serves the CLI, a FastAPI service and a Streamlit dashboard, all runnable with Docker or Podman Compose.

## Retrieval

Retrieval is close to its ceiling: the right page is in the top 8 for 98% of questions. On today's question set, dense-only search does as well as hybrid; keyword-only is clearly worse.

| Search mode (k = 8) | Right page | MRR | Expected evidence found |
| --- | --- | --- | --- |
| Hybrid (vector × 2 + BM25, reciprocal rank fusion) | 98% | 0.86 | 98% |
| Dense only (bge-small) | 100% | 0.87 | 97% |
| Keyword only (BM25) | 90% | 0.78 | 89% |

Earlier in the project, hybrid beat dense-only clearly (95% vs 88% right page). The gap closed as wiki-specific fixes landed, which now carry most of the weight:

- **Title boost:** pages whose title appears in the question get a bonus; generic titles like "Hardmode" are exempt.
- **Fact sources:** for drops, stats, recipes, spawn conditions and progression, structured facts parsed from the wiki's infobox tables go first in the prompt, resolved to the game mode asked about.
- **Search-time deduplication:** strategy-guide pages copy boss infoboxes word for word, which wasted 18 prompt slots across 16 questions; copies are now skipped when filling the top 8.
- **Part-title demotion:** "Wizard" in "Where can I find the Rune Wizard?" pulled in the Wizard NPC's page; pages named only as part of a longer title are now down-weighted ("Plantera's Bulb" still keeps Plantera).

Hybrid stays the default anyway. Retrieval is deterministic, so dense-only's edge is real: 2 multi-page progression questions that hybrid misses. But tested end to end, those 2 answers didn't improve (hybrid already answered them fully from other pages), and dense-only lost expected facts on 12 other questions against 2 gained (all facts 96% → 89%, p 0.007). It drops pages that keyword matching finds, such as Suspicious Looking Eye for "How do I summon the Eye of Cthulhu?". Retrieval hit rate alone would have picked the wrong mode.

**Chunking.** The structure-aware chunker (one chunk per section, its section path on the first line, 512-token limit) was compared with two common baselines, each in its own index with the same 512-token limit and History split:

| Chunking (hybrid, k = 8) | Chunks | Right page | MRR | Expected evidence found |
| --- | --- | --- | --- | --- |
| Structure-aware (default) | 17,256 | 98% | 0.85 | 98% |
| Fixed-size, 300 tokens + 50 overlap | 23,023 | 98% | 0.84 | 92% |
| Semantic (split where neighbouring sentences' embeddings diverge) | 18,922 | 99% | 0.85 | 92% |

All three find the right page; the difference is whether the chunk that carries the fact makes the top 8. Both baselines lose it mostly on the same kind of page: guide sections whose headings say what a list is (the pre-Wall of Flesh "best weapons" lists). Tested end to end, fixed-size chunks gave less complete answers but not less faithful ones: answers fully 94% → 89%, all facts 96% → 91%, faithful 79% → 80%. Read one by one, six of the losses are missing evidence (no Star Cannon for the best pre-Hardmode ranged weapon, no Guide Voodoo Doll for entering Hardmode); the model doesn't invent what's missing, it says less.

**Agent mode for multi-hop questions.** Some answers live on a page the question doesn't name: "Where do I find the NPC that sells Wire?" needs the Mechanic's page, which one search for the question rarely finds. On a separate set of 24 such questions, one-shot retrieval brought the needed evidence for only 8. In agent mode (the default) the model reads the first excerpts, searches the local index for what is missing, and a filter keeps only the found excerpts that are about each search.

| Mode | Multi-hop (24): fully answered | Main set (141): fully answered | Time for 141 |
| --- | --- | --- | --- |
| One-shot | 50% | 94% | 61 min |
| Agent, unfiltered | 79% | 91% | 81 min |
| Agent + filter (default) | 79% | 94% | 83 min |

Unfiltered, the agent searched too much on ordinary questions (up to 11 searches for one recipe) and the extra related-but-useless excerpts made answers worse. The filter removed those losses without losing the multi-hop gain (50% → 79%, p 0.02). A prompt that told the planner to search less, a tight search cap and a "is this enough?" check all cut the multi-hop gain or never let the agent search; the 9B model judged almost every context "sufficient". A loose cap of 10 tool calls stays, because it only stops runaways (one question made 22 recipe lookups).

A harder group of 10 "unlock" questions ("I've beaten the Eater of Worlds, what can I do now?") needs the agent to follow what a boss opens up, such as Meteorites or a new NPC, to that thing's own page. One search brings the full evidence for 2 of them; the agent's answers contain every expected fact for 6 of 10. Prompt hints that told it to search what a boss unlocks fixed single questions but didn't generalise: the planner guesses what to look up (the next bosses' drops) instead of following the unlock.

A cross-encoder reranker was tested and rejected; see Negative results.

## Generation and trust

The answer prompt allows only the numbered sources, asks for a [n] citation after every fact, and requires "the wiki excerpts don't cover it" when they don't. The biggest single quality gain came from fact sources: on the 26 drops, stats and crafting questions, judged faithfulness rose from 75% to 88%.

- **Fact sources over raw infoboxes.** The wiki's infobox lists every game mode at once; the fact source gives only the asked mode. It also fixed a real error: the wiki writes a later boss form's health as "21000/42000", which the model read as single player / multiplayer. Every run before the fix answered Plantera's Expert health wrong, and neither the fact check nor the judge noticed.
- **Fast lookups.** Plain drops and stats questions are answered without reasoning, from the fact source alone: 15 questions went from 8.1 to 1.9 minutes with flat quality.
- **Support signals, not a confidence %.** I tested cheap signals against answer quality. None predicted a good answer well (top-chunk similarity AUC 0.42, citation coverage 0.50; best: a page named in the question, 0.67), so each answer carries a transparent breakdown instead of a made-up percentage.
- **Structured "I don't know".** When the model refuses, the response lists the closest pages found. All 9 out-of-scope questions are refused, with no false refusals among the 131 answerable ones.

## Evaluation

Every change was measured with a paired comparison against a baseline on the same questions, and the LLM judge is treated as a coarse signal because I measured how much it can be trusted.

- **Golden set:** 141 hand-written questions across 26 categories (lookups, progression, multi-page, misspellings, 9 out of scope), each with expected facts, evidence strings and known-mistake checks. A separate set of 34 multi-hop questions (24 plus 10 "unlock" ones) tests answers that need a page the question doesn't name, each fact checked on the wiki.
- **Paired statistics:** `compare.py` reports better/worse counts per question, McNemar's exact test for pass/fail and bootstrap intervals for graded metrics. Most single changes were not significant on their own, which kept me from over-reading small gains.
- **Run-to-run noise:** a second seed of the unchanged setup flips the judge's faithfulness verdict on 42 of 141 questions (net +1 point) and moves "all expected facts" by −4 points (p 0.15). Answer-metric changes of a few points from a single run are within noise; retrieval metrics don't depend on the seed.
- **Judge reliability:** against 62 hand labels, the 9B judge agrees with me on faithfulness at kappa ~0.3. Larger judges (Gemma 4 26B, Qwen3.6-27B) were no better. Its misses are comparison errors, such as quoting a passage that leaves out a condition. Splitting it into two passes (list the claims from the answer alone, then check each one by itself) made it stricter, not better: it caught every unfaithful answer but failed 25 of 32 faithful ones (kappa 0.28 → 0.19 on the 56 labels still judgeable).
- **Citation accuracy:** a separate checker looks at each cited sentence against only the sources it cites, with the quote verified in code. Calibrated on 42 hand labels (kappa 0.43), it finds at least ~88% of citations supported in agent mode (89% one-shot). The checker's own false-alarm rate (~15%) is higher than the 12% it flags, so the true share may be close to 100%.
- **A side finding:** 9 of 12 sentences behind claims the whole-answer judge flagged turned out to be supported by their own citations. The finer-grained check is more trustworthy, even with the same model.

## Speed

A full run went from 72 to 61 minutes (median answer 31 to 25 seconds) with flat quality. Timing showed reasoning takes 77% of the time, and the slowest answers were simple lookups where the model re-checked confusing sources.

- **Fixing the data the model loops on:** mode-labelled stats, the later-form health text, and marking fact sources as authoritative cut the run by 14%.
- **Fast lookups:** no reasoning for plain drops and stats questions saved about 6 more minutes per run.
- **Not kept:** a tighter reasoning cap (−29% time, but answers got sloppier), blocking "Wait" tokens on llama.cpp (−19% time, but less complete), and switching engines (no faster at 77 tokens/s, and answers were worse).

## Negative results

About half of what I tried was measured and dropped. Each one narrowed down where the real problems were. Answer-quality numbers here come from the baseline of their time, some on a subset of questions, so they don't line up with the summary's figures.

| Tried | Measured effect | Why it was dropped |
| --- | --- | --- |
| Cross-encoder rerankers (MiniLM, bge-reranker-base, bge-reranker-v2-m3) | MRR 0.86 → 0.78–0.81; evidence 98% → 94–95% (full set) | Trained on web prose: they push out the wiki tables and item lists that hold the answers |
| Larger judge models (Gemma 4 26B, Qwen3.6-27B) | Faithfulness kappa 0.26–0.31 vs 0.30 (62 hand labels) | Size isn't the judge's problem; its misses are comparison errors |
| Reasoning cap 3,072 → 1,536 tokens | −29% time; faithful 77 → 74% (full set, earlier baseline) | Cut-off reasoning spilled into the answer |
| Faster decoding: llama.cpp instead of Ollama, and blocking "Wait" tokens | Same 77 tokens/s, faithful 90 → 65% (20 questions); blocking: −19% time, fully answered 85 → 65% | No speed gain from the engine, and without re-checking, answers stopped before covering everything |

Three smaller judge and prompt experiments were also dropped: MiniCheck as a second judge, a claim-in-answer check for the judge, and bracketing "two of the following" drop groups.

## Deviations from the guide, and lessons

The project follows Project 6 of the BASWE guide, with deliberate changes where the constraints or the data argued for them.

| Guide suggests | Here | Why |
| --- | --- | --- |
| GPT-4o or Claude Sonnet | Qwen3.5-9B, local | Local-only constraint; forces gains to come from the pipeline |
| OpenAI text-embedding-3-small | bge-small via fastembed (ONNX, CPU) | Local, small, and dense retrieval reaches 100% right page anyway |
| LangChain text splitters | Own structure-aware chunker (section paths, 512 tokens) | Wiki pages are structured; section paths name the page in every chunk. Fixed-size and semantic chunking found 6 points less evidence |
| Cross-encoder reranker | None (tested, rejected) | Every reranker lowered retrieval quality on wiki tables |
| A confidence score | Support signals + status | No cheap signal predicted correctness |

- **Read the data the model reads.** The largest gains came from finding sources the model misreads (unlabelled modes, "21000/42000" health, copied infoboxes), not from prompt tweaks or bigger models.
- **Measure the measuring stick.** Knowing the judge sits at kappa ~0.3 changed how I read every result.
- **Deterministic runs make experiments cheap.** Re-running only the questions whose input changed reproduced a full run byte for byte for 140 of 141 answers.

## Limitations and next steps

The system is reliable on single-page questions; multi-step questions and the evaluation's own precision are the main gaps.

- **Multi-step questions:** agent mode answers most questions that need a second page, but not "unlock" questions, where the next page is what a boss opens: for "What should I do after beating Skeletron?" it searches Skeletron's progression, not the Dungeon's loot, on every seed. It also costs about a third more time per run. A planner that reasons before searching is the next thing to try.
- **Judge precision:** kappa ~0.3 means small quality differences can't be called. A two-pass judge didn't help (above); more hand labels, or a stronger judge than the local 9B, are what's left.
- **Service gaps:** the API has no ingest endpoint or streaming yet; CI is not set up.
