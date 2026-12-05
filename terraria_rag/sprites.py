#!/usr/bin/env python3
"""Download the item sprites the crafting trees show, once, into index/sprites/.

    uv run rag sprites              # every item in the recipes (~4,000, ~1 h at 1 s each)
    uv run rag sprites --limit 20   # a few, to try

terraria.wiki.gg refuses images loaded from another site (a foreign Referer
gets 403, DEVLOG §91), so the tree pages can't link to its sprites; they
load these copies instead (the API serves the folder at /sprites/). Polite
like download.py: one request per second (or slower), its User-Agent and
backoff, and it stops after three 403s in a row. Files already saved are
skipped, and so are sprites the wiki doesn't have (missing.txt), so a second
run only fetches what is new. Sprites: Terraria Wiki, CC BY-NC-SA 4.0; game
art © Re-Logic.
"""
import argparse
import logging
from typing import Any

from .config import add_logging_args, setup_logging
from .download import Blocked, Fetcher
from .trees import SPRITES_DIR, load_recipes, sprite_file, station_names, wiki_icon_url

log = logging.getLogger("rag.sprites")
MISSING = SPRITES_DIR / "missing.txt"


def wanted_items(recipes):
    """Every item a tree can show: recipe results, their ingredients, and the
    crafting stations (for their sprites next to the station's name)."""
    names = set(recipes) | {i["item"] for rs in recipes.values() for r in rs for i in r["ingredients"]}
    names |= {n for rs in recipes.values() for r in rs for n in station_names(r["station"])}
    return sorted(n for n in names if n)


def todo(items, missing):
    """(file name, wiki url) of each sprite not saved yet nor known missing, one per file."""
    out: dict[str, Any] = {}
    for item in items:
        name = sprite_file(item)
        if name and name not in missing and not (SPRITES_DIR / name).is_file():
            out.setdefault(name, wiki_icon_url(item))
    return sorted(out.items())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--delay", type=float, default=1.0, help="seconds between requests (minimum 1)")
    ap.add_argument("--limit", type=int, default=0, help="stop after this many downloads")
    ap.add_argument("--contact", default="", help="an email or URL added to the User-Agent")
    add_logging_args(ap)
    args = ap.parse_args()
    setup_logging(args)

    SPRITES_DIR.mkdir(parents=True, exist_ok=True)
    missing = set(MISSING.read_text().split("\n")) - {""} if MISSING.exists() else set()
    jobs = todo(wanted_items(load_recipes()), missing)
    if args.limit:
        jobs = jobs[:args.limit]
    log.info(f"{len(jobs)} sprites to fetch into {SPRITES_DIR} ({len(missing)} known missing)")
    agent = "terraria-rag-learning/0.1 (personal learning project"
    agent += f"; {args.contact})" if args.contact else ")"
    fetcher = Fetcher(agent, max(1.0, args.delay))
    saved = lost = 0
    try:
        for n, (name, url) in enumerate(jobs, 1):
            got = fetcher.get(url)
            if got is None:  # 404 (or one 403): note it, so a re-run doesn't ask again
                lost += 1
                missing.add(name)
                with MISSING.open("a") as f:
                    f.write(name + "\n")
            else:
                (SPRITES_DIR / name).write_bytes(got[0])
                saved += 1
            if n % 50 == 0 or n == len(jobs):
                print(f"[{n:4}/{len(jobs)} {n / len(jobs):4.0%}] {saved} saved, {lost} missing", flush=True)
    except Blocked as e:
        log.error(str(e))
    log.info(f"done: {saved} saved, {lost} missing")


if __name__ == "__main__":
    main()
