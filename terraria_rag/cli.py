"""The `rag` command: one entry point for every tool in the package (DEVLOG §108).

  uv run rag ask "How do I summon the Eye of Cthulhu?"
  uv run rag eval --answers --seed 42 --save eval/runs/NAME.json
  uv run rag serve                 # the API + web app on 127.0.0.1:8000

Each command is a module of the package with its own options:
`uv run rag <command> --help`.
"""
import importlib
import sys

COMMANDS = {
    "ask": "ask a question (answer with [n] citations)",
    "search": "search the index without the model",
    "serve": "run the API and the web app (uvicorn; extra options go to uvicorn)",
    "eval": "evaluate retrieval, or answers with --answers",
    "judge": "judge an eval run's answers with a model",
    "compare": "compare two judged runs, paired",
    "citecheck": "check an eval run's citations sentence by sentence",
    "download": "download the wiki (or re-extract saved HTML with --from-html)",
    "extract": "turn one saved wiki page into text",
    "chunk": "split the text into chunks (data/chunks.jsonl)",
    "index": "build the vector and BM25 indexes from the chunks",
    "facts": "build the fact tables (data/index/facts.json) from the saved HTML",
    "trees": "print or render a crafting tree",
    "sprites": "download the item sprites for the crafting trees",
}


def usage():
    width = max(map(len, COMMANDS))
    lines = [__doc__.strip(), "", "commands:"] + [f"  {name:<{width}}  {text}" for name, text in COMMANDS.items()]
    return "\n".join(lines)


def serve(args):
    from uvicorn.main import main as uvicorn
    defaults = [] if any(a.startswith("--host") for a in args) else ["--host", "127.0.0.1"]
    uvicorn.main(args=["terraria_rag.api:app", *defaults, *args], prog_name="rag serve")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] in ("-h", "--help"):
        print(usage())
        return
    command, args = argv[0], argv[1:]
    if command not in COMMANDS:
        sys.exit(f"rag: unknown command {command!r}\n\n{usage()}")
    if command == "serve":
        return serve(args)
    sys.argv = [f"rag {command}", *args]  # the module's argparse shows "rag <command>" in its usage
    importlib.import_module(f"terraria_rag.{command}").main()


if __name__ == "__main__":
    main()
