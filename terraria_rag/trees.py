#!/usr/bin/env python3
"""Crafting trees from the wiki's recipe tables, drawn like the wiki's.

Usage:
    uv run rag trees "Zenith"                     # text tree + trees/Zenith.html
    uv run rag trees "Terra Blade" --depth 3      # stop after 3 levels
    uv run rag trees "Night's Edge" --no-html     # text only

The recipes come from index/facts.json (facts.py: every `table.recipes` on the
saved wiki pages). An item's tree is its recipe, then each ingredient's
recipe, down to materials nobody crafts (ores, Gel, Wood). The recipe graph
also holds things that aren't crafting, so a recipe is skipped when it is:
- a Shimmer transmutation, an Extractinator result, or has no station
  (wood-type conversions);
- a reverse craft: an ingredient is itself made from the result (Iron Bar
  from Iron Fences, Wood from Wood Shelves).
Of the rest, the first recipe listed on the result's own page is used; the
others are counted as alternatives ("or 1 other recipe", e.g. the Crimson
version). The HTML page shows each item with its wiki sprite, amount and
crafting station, plus the raw materials the whole tree needs. Sprites come
from index/sprites/ (sprites.py downloads them once: terraria.wiki.gg refuses
hotlinked images, DEVLOG §91); an item without a saved sprite has none.
"""
import argparse
import gzip
import html
import json
import os
import re
from collections import defaultdict
from pathlib import Path
from typing import Any
from urllib.parse import quote, unquote

from .config import HTML_DIR, INDEX_DIR, TREES_DIR

# HTML_DIR (config): the saved wiki pages (download.py)
FACTS = INDEX_DIR / "facts.json"
OUT_DIR = TREES_DIR
SPRITES_DIR = INDEX_DIR / "sprites"  # sprites.py; the API serves it at /sprites/
WIKI = "https://terraria.wiki.gg"
NOT_CRAFTING = {"", "Shimmer", "Chlorophyte Extractinator"}
MAX_DEPTH = 8


def load_recipes(path=FACTS):
    """result name -> its recipes, in the order the wiki lists them."""
    by_result = defaultdict(list)
    for r in json.loads(Path(path).read_text(encoding="utf-8"))["recipes"]:
        by_result[r["result"]].append(r)
    return by_result


def _percent(rate):
    """A rate text as a percentage: "25%", "1/7 (14.29%)" -> 14.29, "1/4" -> 25."""
    m = re.search(r"(\d+(?:\.\d+)?)\s*%", rate)
    if m:
        return float(m[1])
    m = re.search(r"(\d+)\s*/\s*(\d+)", rate)
    return 100 * int(m[1]) / int(m[2]) if m and int(m[2]) else 0.0


def _no_platform(rate):
    """A rate without its platform note: "25% (Desktop, Console and Mobile versions)" -> "25%"."""
    return re.sub(r"\s*\([^()]*versions?\)", "", rate or "").strip(" /")


def _rate_value(entry):
    """The highest chance of an entry over the difficulties (for sorting)."""
    return max((_percent(v) for v in entry["rate"].values()), default=0.0)


def load_drops(path=FACTS):
    """item -> who drops it, likeliest first: [{"source", "url", "rate":
    {difficulty: "25%"}, "quantity", "bag", "condition"}]. One entry per
    source and kind (the kill, or its Treasure Bag): the first row the wiki
    lists, which is the current version's. Platform notes are cut from rates.
    The link is the source's own page (facts give bosses their guide page)."""
    out: defaultdict[str, dict] = defaultdict(dict)
    for npc in json.loads(Path(path).read_text(encoding="utf-8"))["npcs"]:
        for d in npc["drops"]:
            key = (npc["name"], bool(d["from_treasure_bag"]))
            if key in out[d["item"]]:
                continue
            rate = {k: _no_platform(v) for k, v in d["rate"].items() if v}
            out[d["item"]][key] = {"source": npc["name"], "url": f"{WIKI}/wiki/{quote(page_of(npc['name']))}", "rate": {k: v for k, v in rate.items() if v},
                                   "quantity": d["quantity"], "bag": bool(d["from_treasure_bag"]),
                                   "condition": d["condition"]}
    return {item: sorted(found.values(), key=lambda e: -_rate_value(e)) for item, found in out.items()}


def load_sources(path=FACTS):
    """item -> where it is obtained, from its page's "Obtained from" box
    (chests, crates, enemies, bags; facts.parse_sources), in load_drops'
    format and order. Rows for different difficulties of one entity merge
    into one entry; the note goes in brackets ("Gold Chest (Dungeon)")."""
    facts = json.loads(Path(path).read_text(encoding="utf-8"))
    out = {}
    for item, rows in facts.get("sources", {}).items():
        found: dict[str, Any] = {}
        for r in rows:
            name = r["entity"] + (f" ({r['note']})" if r["note"] else "")
            e = found.setdefault(name, {"source": name, "rate": {}, "quantity": r["quantity"], "bag": False,
                                        "condition": None,
                                        "url": f"{WIKI}{r['href']}" if (r["href"] or "").startswith("/wiki/")
                                        else f"{WIKI}/wiki/{quote(page_of(r['entity']))}"})
            for mode, rate in r["rate"].items():
                if _no_platform(rate):
                    e["rate"].setdefault(mode, _no_platform(rate))
        out[item] = sorted(found.values(), key=lambda e: -_rate_value(e))
    return out


def load_obtained(path=FACTS):
    """item -> where to get it: its page's "Obtained from" box when it has
    one (the wiki's full list: chests, crates, enemies), else the enemies
    whose drop tables list it (load_drops)."""
    return {**load_drops(path), **load_sources(path)}


def load_shops(path=FACTS):
    """item -> the town NPCs that sell it: [{"seller", "url", "cost",
    "availability", "section"}] (facts.parse_shops; section = the Traveling
    Merchant's rarity, "Decor", ...), cheapest first."""
    out = defaultdict(list)
    for r in json.loads(Path(path).read_text(encoding="utf-8")).get("shops", []):
        out[r["item"]].append({"seller": r["seller"], "url": f"{WIKI}/wiki/{quote(page_of(r['seller']))}",
                               "cost": r["cost"], "availability": r["availability"], "section": r["section"]})
    return {item: sorted(rows, key=lambda r: _copper(r["cost"])) for item, rows in out.items()}


COIN = {"Platinum": 1_000_000, "Gold": 10_000, "Silver": 100, "Copper": 1}


def _copper(cost):
    """A price text in copper coins ("1 Gold 50 Silver" -> 15000), for sorting;
    other prices (Defender Medals, ...) sort last."""
    found = re.findall(r"(\d+)\s*(Platinum|Gold|Silver|Copper)", cost or "")
    return sum(int(n) * COIN[c] for n, c in found) if found else float("inf")


# Generic station names -> the item whose sprite stands for them; None = no sprite.
STATION_SPRITE = {"Pre-Hardmode Anvil": "Iron Anvil", "Hardmode Anvil": "Mythril Anvil", "Altar": "Demon Altar",
                  "Placed Bottle": "Bottle", "By Hand": None, "Water": None, "Water fountain": None, "Honey": None,
                  "Lava": None, "Shimmer": None}


def station_names(station):
    """The stations a recipe's station text names, for their sprites:
    "Iron Anvil or Lead Anvil" -> both; version notes dropped; generic
    names mapped (STATION_SPRITE)."""
    plain = re.sub(r"\s*\([^()]*\)", "", station or "")
    names = [n.strip() for n in re.split(r"\s+(?:or|and)\s+|,\s*", plain) if n.strip()]
    return [STATION_SPRITE.get(n, n) for n in names if STATION_SPRITE.get(n, n)]


MAX_DROPS_SHOWN = 6


def page_of(name):
    return name.replace(" ", "_")


def crafting_recipes(item, recipes):
    """The recipes that really craft `item` (see the module docstring), the
    one on the item's own page first."""
    def is_reverse(r):
        return any(any(i["item"] == item for i in other["ingredients"])
                   for ing in r["ingredients"] for other in recipes.get(ing["item"], []))
    good = [r for r in recipes.get(item, [])
            if r["station"].split(" (")[0] not in NOT_CRAFTING and r["ingredients"] and not is_reverse(r)]
    return sorted(good, key=lambda r: r["page"] != page_of(item))  # stable: wiki order otherwise


def build(item, recipes, amount=1, depth=MAX_DEPTH, path=()):
    """{"item", "amount", "station", "alternatives", "children"} for `item`,
    `amount` of it. Leaves: base materials, cycles, or the depth limit."""
    node = {"item": item, "amount": amount, "station": None, "alternatives": 0, "children": []}
    options = crafting_recipes(item, recipes) if depth > 0 and item not in path else []
    if not options:
        return node
    recipe = options[0]
    made = to_int(recipe["amount"]) or 1
    batches = -(-amount // made)  # recipes make `made` at once: round up
    node.update(station=recipe["station"], alternatives=len(options) - 1, made=made)
    node["children"] = [build(i["item"], recipes, (to_int(i["amount"]) or 1) * batches, depth - 1, path + (item,))
                        for i in recipe["ingredients"]]
    return node


def to_int(text):
    m = re.search(r"\d+", (text or "").replace(",", ""))
    return int(m[0]) if m else None


def raw_materials(node, totals=None):
    """Leaf item -> total amount over the whole tree."""
    totals = {} if totals is None else totals
    if not node["children"]:
        totals[node["item"]] = totals.get(node["item"], 0) + node["amount"]
    for child in node["children"]:
        raw_materials(child, totals)
    return totals


def as_text(node, prefix="", last=True, root=True):
    """The tree as indented text, like `tree`."""
    line = f"{node['item']} ×{node['amount']}"
    if node["station"]:
        line += f"   [{node['station'].split(' (')[0]}"
        line += f"; or {node['alternatives']} other recipe{'s' if node['alternatives'] > 1 else ''}]" \
            if node["alternatives"] else "]"
    out = [line if root else f"{prefix}{'└─ ' if last else '├─ '}{line}"]
    kids = node["children"]
    for n, child in enumerate(kids):
        out += as_text(child, "" if root else prefix + ("   " if last else "│  "), n == len(kids) - 1, False)
    return out


_ICONS: dict[str, Any] = {}


def wiki_icon_url(item):
    """The wiki's sprite for an item: the image on its saved page whose file
    is named after the item (.png, or .gif for animated ones such as Soul of
    Fright), else File:<Name>.png. "Any …" groups have none."""
    if item.startswith("Any "):
        return None
    if item not in _ICONS:
        name = page_of(item)
        found = None
        saved = HTML_DIR / f"{name}.html.gz"
        if saved.exists():
            page = gzip.open(saved, "rt", encoding="utf-8", errors="replace").read()
            names = f"{re.escape(name)}|{re.escape(quote(name, safe=''))}"  # raw or %-encoded (Light%27s)
            m = re.search(rf'src="(/images/(?:{names})\.(?:png|gif))', page)
            found = f"{WIKI}{m[1]}" if m else None
        _ICONS[item] = found or f"{WIKI}/images/{quote(name)}.png"
    return _ICONS[item]


def sprite_file(item):
    """The file name of an item's sprite in SPRITES_DIR ("Soul_of_Fright.gif"),
    or None for items without one."""
    url = wiki_icon_url(item)
    return unquote(url.rsplit("/", 1)[1]) if url else None


def icon_url(item, base="/sprites/"):
    """Where the page loads an item's sprite from: `base` + its file, if
    sprites.py saved it; else None (no sprite, rather than a hotlink the wiki
    refuses)."""
    name = sprite_file(item)
    return base + quote(name) if name and (SPRITES_DIR / name).is_file() else None


CSS = """
body { font-family: system-ui, sans-serif; background: #0b0d14; color: #eef0f5; margin: .6rem; }
body.embed { margin: 0; padding: .6rem; } body.embed h1 { display: none; }
h1 { font-size: 1.4rem; } a { color: #8fd3ff; text-decoration: none; }
.tree, .tree ul { display: flex; justify-content: center; padding: 1.2rem 0 0; margin: 0; position: relative; }
.tree li { list-style: none; text-align: center; position: relative; padding: 1.2rem .35rem 0; }
/* connectors: a line up from each item, joined across siblings */
.tree li::before, .tree li::after { content: ""; position: absolute; top: 0; width: 50%; height: 1.2rem;
  border-top: 2px solid #2b3040; }
.tree li::before { right: 50%; } .tree li::after { left: 50%; border-left: 2px solid #2b3040; }
.tree li:only-child::before, .tree li:only-child::after { display: none; }
.tree li:only-child { padding-top: 0; }
.tree li:first-child::before, .tree li:last-child::after { border: 0 none; }
.tree li:last-child::before { border-right: 2px solid #2b3040; border-radius: 0 6px 0 0; }
.tree li:first-child::after { border-radius: 6px 0 0 0; }
.tree ul::before { content: ""; position: absolute; top: 0; left: 50%; height: 1.2rem; border-left: 2px solid #2b3040; }
.tree > li { padding-top: 0; } .tree > li::before, .tree > li::after { display: none; }
.item { display: inline-block; background: #1a1e28; border: 1px solid #2b3040; border-radius: 6px;
  padding: .4rem .6rem; min-width: 6rem; }
img { -webkit-user-drag: none; user-select: none; }
#canvas img { pointer-events: none; }  /* a drag on a sprite moves the tree, a tap reaches the item */
.item img { image-rendering: pixelated; max-height: 40px; max-width: 48px; display: block; margin: 0 auto .2rem; }
.name { font-weight: 600; font-size: .85rem; } .amount { color: #a3a9b8; font-size: .8rem; font-variant-numeric: tabular-nums; }
.station { color: #8fd694; font-size: .7rem; margin-top: .15rem; }
.item .station img, #panel .station img { display: inline-block; height: 16px; max-width: 24px; margin: 0 3px 0 0;
  vertical-align: middle; image-rendering: pixelated; }
.alt { color: #a3a9b8; font-size: .65rem; }
.raw { margin-top: 2rem; } .raw span { display: inline-block; margin: .2rem .5rem; }
.raw img { image-rendering: pixelated; height: 20px; vertical-align: middle; margin-right: .2rem; }
.credit { margin-top: 2rem; font-size: .75rem; color: #a3a9b8; }
/* pan / zoom viewport: the tree keeps its natural width (nothing clipped), the viewport scrolls */
.toolbar { display: flex; gap: .4rem; align-items: center; margin-bottom: .4rem; }
.toolbar button { background: #1a1e28; color: #eef0f5; border: 1px solid #2b3040; border-radius: 6px;
  font-size: 1rem; min-width: 2.4rem; padding: .25rem .6rem; cursor: pointer; }
.toolbar .hint { color: #a3a9b8; font-size: .75rem; }
#viewport { height: 640px; overflow: hidden; border: 1px solid #232836; border-radius: 8px; cursor: grab;
  touch-action: none; user-select: none; background: #07080d; position: relative; }
#viewport.dragging { cursor: grabbing; }
#canvas { width: max-content; padding: 1rem; position: absolute; left: 0; top: 0;
  transform-origin: 0 0; will-change: transform; }
.item { cursor: pointer; position: relative; }
.item.have { opacity: .45; } .item.sel { outline: 2px solid #f6d55c; }
.toggle { display: block; margin: .25rem auto 0; background: #232836; color: #eef0f5; border: 0;
  border-radius: 4px; font-size: .7rem; padding: .05rem .5rem; cursor: pointer; }
#panel { margin-top: .6rem; background: #11141c; border: 1px solid #2b3040; border-radius: 8px; padding: .6rem .8rem; }
#panel .phead { display: flex; align-items: center; gap: .4rem; margin-bottom: .4rem; }
#panel .phead img { image-rendering: pixelated; max-height: 32px; }
#panel .close { margin-left: auto; background: none; border: 0; color: #a3a9b8; font-size: 1rem; cursor: pointer; }
#panel .recipe { margin: .3rem 0; font-size: .85rem; } #panel .recipe.chosen { color: #fff; }
#panel .pick { background: none; border: 0; color: #f6d55c; font-size: 1rem; cursor: pointer; margin-right: .3rem; }
#panel .have-toggle { display: block; margin: .3rem 0 .5rem; font-weight: 500; }
.muted { color: #a3a9b8; font-size: .8rem; }
#panel .dhead { font-size: .85rem; margin: .2rem 0; }
#panel .drops { margin: .2rem 0 .6rem; padding-left: 1.1rem; }
#panel .drops li { margin: .3rem 0; font-size: .88rem; }
#panel .drops .rateline { font-size: .82rem; margin-left: .1rem; }
#panel .drops .mode { color: #a3a9b8; }
#panel .drops .rate { color: #eef0f5; font-weight: 500; font-variant-numeric: tabular-nums; }
#panel .drops .qty { color: #a3a9b8; margin-left: .35rem; }
#panel .drops .tag { font-size: .66rem; background: #232836; border-radius: 4px; padding: .05rem .35rem; margin-left: .4rem; }
.raw h2 { font-size: 1.1rem; }
/* embedded in the web app (?embed=1): the tree fills the frame, everything
   else floats over it */
body.embed { height: 100vh; overflow: hidden; position: relative; }
body.embed #viewport { position: absolute; inset: 0; height: auto; border: 0; border-radius: 0;
  background: radial-gradient(ellipse at 50% 0%, #121621, #07080d 70%); }
.float { background: rgba(17, 20, 28, .94); border: 1px solid #2b3040; border-radius: 12px;
  box-shadow: 0 8px 24px rgba(0, 0, 0, .45); }
body.embed .toolbar { position: absolute; left: 12px; bottom: 12px; z-index: 3; margin: 0; padding: .3rem;
  border-radius: 12px; }
body.embed .toolbar button { border-radius: 8px; background: transparent; border-color: transparent; }
body.embed .toolbar button:hover { background: #1a1e28; }
body.embed .toolbar .hint { padding-right: .6rem; }
body.embed #panel { position: absolute; top: 12px; right: 12px; z-index: 4; margin: 0; width: min(340px, calc(100% - 24px));
  max-height: calc(100% - 24px); overflow: auto; }
body.embed .raw { position: absolute; right: 12px; bottom: 12px; z-index: 3; margin: 0; padding: .5rem .9rem;
  width: min(340px, calc(100% - 24px)); max-height: 45%; overflow: auto; }
body.embed .raw h2 { font-size: .9rem; margin: .2rem 0 .4rem; cursor: pointer; user-select: none; }
body.embed .raw h2::after { content: ' ▾'; color: #a3a9b8; }
body.embed .raw.closed h2::after { content: ' ▸'; }
body.embed .raw.closed #rawlist { display: none; }
body.embed .raw span { font-size: .85rem; }
body.embed .credit { position: absolute; left: 14px; top: 8px; margin: 0; font-size: .65rem; opacity: .7; z-index: 2; }
body.embed #panel:not([hidden]) ~ .raw { display: none; }  /* details replace the materials while open */
@media (max-width: 700px) {
  body.embed .toolbar .hint { display: none; }
  body.embed .raw { left: 12px; right: auto; bottom: 64px; width: calc(100% - 24px); }
}
"""

# The page draws the tree itself from embedded data (graph(): every recipe
# reachable from the item, alternatives included), so it can react without a
# reload: collapse a branch, tap an item for its details, mark it "I have
# this" (its branch stops, the raw materials update; kept in localStorage),
# switch an item's recipe among its alternatives. Pan and zoom use pointer
# events, so one finger / the mouse drags and two fingers pinch the same way
# on a phone and a PC (inside an iframe the browser's own pinch-zoom doesn't
# reach the page); CSS zoom keeps scrolling exact; a drag isn't a tap.
# Names are only ever inserted as text (textContent), never as HTML.
SCRIPT = """
const D = JSON.parse(document.getElementById('data').textContent);
const KEY = 'terraria-rag-have';
let have = new Set(); try { have = new Set(JSON.parse(localStorage.getItem(KEY) || '[]')); } catch (e) {}
const choice = {}, collapsed = new Set();
let selected = null;
const vp = document.getElementById('viewport'), cv = document.getElementById('canvas');
const pct = document.getElementById('pct'), panel = document.getElementById('panel');
const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls;
  if (text != null) e.textContent = text; return e; };
const station = s => (s || '').split(' (')[0];
const recipeOf = item => { const it = D.items[item]; return it && it.recipes.length ? it.recipes[choice[item] || 0] : null; };

function grow(item, amount, path, depth) {
  const key = path.concat(item).join('\\u203a');
  const r = depth > 0 && !path.includes(item) && !have.has(item) ? recipeOf(item) : null;
  const n = {item, amount, recipe: r, key, children: []};
  if (r) {
    const batches = Math.ceil(amount / r.made);
    n.children = r.ingredients.map(([i, a]) => grow(i, a * batches, path.concat(item), depth - 1));
  }
  return n;
}
function totals(n, acc) {
  if (have.has(n.item)) return acc;
  if (!n.children.length) acc[n.item] = (acc[n.item] || 0) + n.amount;
  n.children.forEach(c => totals(c, acc)); return acc;
}
// a station with its sprite(s): "[anvil] Mythril Anvil or Orichalcum Anvil"
function stationEl(s, tag) {
  const d = el(tag || 'div', 'station');
  ((D.stations || {})[s] || []).forEach(u => { const i = el('img'); i.src = u; i.alt = ''; i.loading = 'lazy';
    i.onerror = () => i.remove(); d.append(i); });
  d.append(document.createTextNode(station(s))); return d;
}
function icon(item) { const u = D.items[item] && D.items[item].icon; if (!u) return null;
  const i = el('img'); i.src = u; i.alt = ''; i.loading = 'lazy'; i.onerror = () => i.remove(); return i; }

function drawNode(n) {
  const li = el('li'), box = el('div', 'item');
  if (have.has(n.item)) box.classList.add('have');
  if (selected && selected.key === n.key) box.classList.add('sel');
  const ic = icon(n.item); if (ic) box.append(ic);
  box.append(el('div', 'name', n.item), el('div', 'amount', '\\u00d7' + n.amount));
  if (n.recipe) box.append(stationEl(n.recipe.station));
  const alts = (D.items[n.item] || {recipes: []}).recipes.length;
  if (alts > 1 && !have.has(n.item)) box.append(el('div', 'alt', 'recipe ' + ((choice[n.item] || 0) + 1) + ' of ' + alts));
  if (have.has(n.item)) box.append(el('div', 'alt', '\\u2713 have'));
  if (n.children.length) {
    const t = el('button', 'toggle', collapsed.has(n.key) ? '\\u25b8 ' + n.children.length : '\\u25be');
    t.title = collapsed.has(n.key) ? 'show ingredients' : 'hide ingredients';
    t.dataset.toggle = n.key;
    box.append(t);
  }
  box.dataset.key = n.key; nodes.set(n.key, n);
  li.append(box);
  if (n.children.length && !collapsed.has(n.key)) { const ul = el('ul'); n.children.forEach(c => ul.append(drawNode(c))); li.append(ul); }
  return li;
}

function drawPanel() {
  panel.replaceChildren();
  if (!selected) { panel.hidden = true; return; }
  panel.hidden = false;
  const item = selected.item, it = D.items[item] || {recipes: [], url: ''};
  const head = el('div', 'phead'); const ic = icon(item); if (ic) head.append(ic);
  head.append(el('b', null, item), el('span', 'amount', ' \\u00d7' + selected.amount));
  const close = el('button', 'close', '\\u2715'); close.onclick = () => { selected = null; draw(); }; head.append(close);
  panel.append(head);
  const hv = el('label', 'have-toggle'); const cb = el('input'); cb.type = 'checkbox'; cb.checked = have.has(item);
  cb.onchange = () => { cb.checked ? have.add(item) : have.delete(item);
    try { localStorage.setItem(KEY, JSON.stringify([...have])); } catch (e) {} draw(); };
  hv.append(cb, document.createTextNode(' I have this'));
  panel.append(hv);
  if (!it.recipes.length) drawDrops(it);
  if (it.sold && it.sold.length) drawSold(it, it.recipes.length ? 'Also sold by:' : 'Sold by:');
  it.recipes.forEach((r, i) => {
    const row = el('div', 'recipe' + ((choice[item] || 0) === i ? ' chosen' : ''));
    if (it.recipes.length > 1) { const b = el('button', 'pick', (choice[item] || 0) === i ? '\\u25cf' : '\\u25cb');
      b.title = 'use this recipe'; b.onclick = () => { choice[item] = i; draw(); }; row.append(b); }
    row.append(el('span', null, (r.made > 1 ? r.made + ' from: ' : '') + r.ingredients.map(([n, a]) => n + ' \\u00d7' + a).join(', ')));
    const at = stationEl(r.station, 'span'); at.prepend(document.createTextNode(' @ ')); row.append(at);
    panel.append(row);
  });
  const a = el('a', null, 'Open on the wiki \\u2197'); a.href = it.url; a.target = '_blank'; a.rel = 'noopener';
  panel.append(a);
}

// [[label, chance]]: difficulties with the same chance share a line
// ("Normal: 25%", "Expert/Master: 43.75%"); the same everywhere -> "All modes"
const MODE_NAMES = {classic: 'Normal', expert: 'Expert', master: 'Master'};
function rateLines(r) {
  const groups = [];
  ['classic', 'expert', 'master'].forEach(m => {
    if (!r[m]) return;
    const last = groups[groups.length - 1];
    if (last && last.value === r[m]) last.modes.push(m); else groups.push({value: r[m], modes: [m]});
  });
  if (groups.length === 1 && groups[0].modes.length === 3) return [['All modes', groups[0].value]];
  return groups.map(g => [g.modes.map(m => MODE_NAMES[m]).join('/'), g.value]);
}
function drawDrops(it) {
  if (!it.drops || !it.drops.length) {
    if (!it.sold || !it.sold.length)
      panel.append(el('div', 'muted', 'The wiki lists no chest, crate, enemy or shop for it: found in the world or fished.'));
    return;
  }
  panel.append(el('div', 'dhead', 'Obtained from:'));
  const ul = el('ul', 'drops');
  it.drops.forEach(d => {
    const li = el('li');
    const a = el('a', null, d.source); a.href = d.url; a.target = '_blank'; a.rel = 'noopener'; li.append(a);
    if (d.bag) li.append(el('span', 'tag', 'Treasure Bag'));
    if (d.quantity && d.quantity !== '1') li.append(el('span', 'qty', '\u00d7' + d.quantity));
    rateLines(d.rate).forEach(([label, value]) => {
      const line = el('div', 'rateline'); line.append(el('span', 'mode', label + ': '), el('span', 'rate', value));
      li.append(line);
    });
    if (d.condition) li.append(el('div', 'muted', d.condition));
    ul.append(li);
  });
  panel.append(ul);
  if (it.more_drops) panel.append(el('div', 'muted', '+ ' + it.more_drops + ' more on the wiki'));
}

function drawSold(it, title) {
  panel.append(el('div', 'dhead', title));
  const ul = el('ul', 'drops');
  it.sold.forEach(s => {
    const li = el('li');
    const a = el('a', null, s.seller); a.href = s.url; a.target = '_blank'; a.rel = 'noopener'; li.append(a);
    if (s.section) li.append(el('span', 'tag', s.section));
    const line = el('div', 'rateline'); line.append(el('span', 'mode', 'Cost: '), el('span', 'rate', s.cost)); li.append(line);
    if (s.availability && s.availability !== 'Always available.') li.append(el('div', 'muted', s.availability));
    ul.append(li);
  });
  panel.append(ul);
}

const nodes = new Map();  // key -> node, for taps
function draw() {
  nodes.clear();
  const root = grow(D.root, D.amount, [], D.depth);
  const ul = el('ul', 'tree'); ul.append(drawNode(root));
  cv.replaceChildren(ul);
  const list = document.getElementById('rawlist'); list.replaceChildren();
  Object.entries(totals(root, {})).sort((x, y) => y[1] - x[1] || x[0].localeCompare(y[0])).forEach(([k, v]) => {
    const s = el('span'); const ic = icon(k); if (ic) s.append(ic);
    s.append(document.createTextNode(k + ' '), el('span', 'amount', '\\u00d7' + v)); list.append(s); });
  if (!list.children.length) list.append(el('span', 'muted', 'Nothing left to gather.'));
  drawPanel();
}
document.getElementById('reset').onclick = () => { have.clear(); try { localStorage.removeItem(KEY); } catch (e) {}
  collapsed.clear(); for (const k in choice) delete choice[k]; selected = null; draw(); };

let z = 1, tx = 0, ty = 0, moved = false, start = null;
const pts = new Map();
// The canvas is moved and scaled with a transform (no scrolling, no CSS zoom):
// the same on every browser. A point (cx, cy) in the viewport stays put while zooming.
function apply() { cv.style.transform = `translate(${tx}px, ${ty}px) scale(${z})`; pct.textContent = Math.round(z * 100) + '%'; }
function setZoom(nz, cx, cy) {
  touched = true;
  if (!(z > 0)) z = 1;                     // never stuck on a NaN zoom
  nz = Math.min(3, Math.max(0.05, nz));
  cx = cx ?? vp.clientWidth / 2; cy = cy ?? vp.clientHeight / 2;
  tx = cx - (cx - tx) * nz / z; ty = cy - (cy - ty) * nz / z; z = nz; apply();
}
function fit() {
  // a hidden frame (the web app's other tab, a closed preview) has no size:
  // 0/0 would make the zoom NaN, and every transform after it invalid (§96)
  if (!vp.clientWidth || !vp.clientHeight || !cv.offsetWidth || !cv.offsetHeight) return;
  z = Math.min(1, vp.clientWidth / cv.offsetWidth, vp.clientHeight / cv.offsetHeight);
  tx = (vp.clientWidth - cv.offsetWidth * z) / 2; ty = 0; apply();
}
let touched = false;     // the user moved or zoomed: don't reset their view any more
function firstView() {   // a phone can't show a big tree whole and readable: start readable, top centred
  if (touched || !vp.clientWidth || !vp.clientHeight) return;
  fit();
  if (z < 0.5) { z = 0.6; tx = (vp.clientWidth - cv.offsetWidth * z) / 2; ty = 0; apply(); }
}
document.getElementById('zi').onclick = () => setZoom(z * 1.25);
document.getElementById('zo').onclick = () => setZoom(z / 1.25);
document.getElementById('fit').onclick = fit;
vp.addEventListener('wheel', e => {
  e.preventDefault(); touched = true;     // the tree takes the wheel, not the page around it
  const unit = e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? vp.clientHeight : 1;   // lines / pages -> px
  // the wheel zooms at the pointer (as the user asked, §98); dragging moves.
  // Ctrl+wheel (a trackpad pinch) sends small steps: zoom those faster
  const r = vp.getBoundingClientRect(), k = e.ctrlKey ? 0.01 : 0.002;   // ~1.2x per wheel notch
  setZoom(z * Math.exp(-e.deltaY * unit * k), e.clientX - r.left, e.clientY - r.top);
}, {passive: false});
vp.addEventListener('dragstart', e => e.preventDefault());
const raw = document.querySelector('.raw');
raw.querySelector('h2').onclick = () => raw.classList.toggle('closed');
if (document.body.classList.contains('embed') && innerWidth < 700) raw.classList.add('closed');
vp.addEventListener('pointerdown', e => {
  touched = true;
  pts.set(e.pointerId, {x: e.clientX, y: e.clientY});
  if (pts.size === 1) { moved = false; start = {x: e.clientX, y: e.clientY}; }
  else moved = true;                       // a second finger: a pinch, never a tap
});
vp.addEventListener('pointermove', e => {
  if (!pts.has(e.pointerId)) return;
  const prev = pts.get(e.pointerId), cur = {x: e.clientX, y: e.clientY};
  if (!moved && Math.hypot(cur.x - start.x, cur.y - start.y) > 8) {
    moved = true;                          // a drag starts: from now on this pointer is ours
    try { vp.setPointerCapture(e.pointerId); } catch (err) {}
    vp.classList.add('dragging');
  }
  if (pts.size === 2) {                    // pinch
    const [a, b] = [...pts.values()];
    const other = a === prev ? b : a;
    const d0 = Math.hypot(prev.x - other.x, prev.y - other.y), d1 = Math.hypot(cur.x - other.x, cur.y - other.y);
    const r = vp.getBoundingClientRect();
    if (d0 > 0) setZoom(z * d1 / d0, (cur.x + other.x) / 2 - r.left, (cur.y + other.y) / 2 - r.top);
  } else if (moved) {                      // drag
    tx += cur.x - prev.x; ty += cur.y - prev.y; apply();
  }
  pts.set(e.pointerId, cur);
});
function tap(x, y) {                       // what is under the finger: a toggle, an item, or nothing
  const t = document.elementFromPoint(x, y); if (!t) return;
  const tog = t.closest('[data-toggle]');
  if (tog) { const k = tog.dataset.toggle; collapsed.has(k) ? collapsed.delete(k) : collapsed.add(k); draw(); return; }
  const box = t.closest('.item[data-key]');
  if (box) { const n = nodes.get(box.dataset.key); selected = {item: n.item, amount: n.amount, key: n.key}; draw();
    if (!document.body.classList.contains('embed')) panel.scrollIntoView({behavior: 'smooth', block: 'nearest'}); }
}
vp.addEventListener('pointerup', e => {
  const single = pts.size === 1;
  pts.delete(e.pointerId);
  if (single && !moved) tap(e.clientX, e.clientY);
  if (!pts.size) vp.classList.remove('dragging');
});
vp.addEventListener('pointercancel', e => { pts.delete(e.pointerId); if (!pts.size) vp.classList.remove('dragging'); });
draw();
// the first view needs the frame's real size: now if it is shown, else when
// it first gets one (switching to the tree tab, opening a preview), and
// again whenever the frame or the tree changes size, until the user moves it
// (sprites in a hidden frame only load once it is shown, and grow the tree)
const sizes = new ResizeObserver(firstView); sizes.observe(vp); sizes.observe(cv);
window.addEventListener('load', firstView);
"""


def graph(item, recipes, depth=MAX_DEPTH, sprite_base="/sprites/", drops=None, shops=None):
    """Every item reachable from `item` through crafting recipes, alternatives
    included, down to `depth` levels: {name: {"icon", "url", "recipes":
    [{"station", "made", "ingredients": [[name, amount], ...]}]}}. The page
    builds the tree from this, whichever recipes the user picks. Items nobody
    crafts also get "drops" (load_obtained: where to get them, at most
    MAX_DROPS_SHOWN) and "more_drops" (how many sources were left out); any
    item a town NPC sells gets "sold" (load_shops)."""
    items, frontier = {}, [(item, 0)]
    while frontier:
        name, level = frontier.pop()
        if name in items:
            continue
        options = crafting_recipes(name, recipes) if level < depth else []
        items[name] = {"icon": icon_url(name, sprite_base), "url": f"{WIKI}/wiki/{quote(page_of(name))}",
                       "recipes": [{"station": r["station"], "made": to_int(r["amount"]) or 1,
                                    "ingredients": [[i["item"], to_int(i["amount"]) or 1] for i in r["ingredients"]]}
                                   for r in options]}
        if drops and not options and not crafting_recipes(name, recipes) and drops.get(name):
            items[name]["drops"] = drops[name][:MAX_DROPS_SHOWN]
            items[name]["more_drops"] = max(0, len(drops[name]) - MAX_DROPS_SHOWN)
        if shops and shops.get(name):
            items[name]["sold"] = shops[name][:MAX_DROPS_SHOWN]
        frontier += [(i["item"], level + 1) for r in options for i in r["ingredients"]]
    return items


def as_html(item, recipes, amount=1, depth=MAX_DEPTH, sprite_base="/sprites/", embed=False, drops=None, shops=None):
    """A standalone page: the tree drawn top-down like the wiki's crafting
    trees, interactive (see SCRIPT), with the raw materials still needed.
    sprite_base: where the page finds index/sprites/ (the API serves it at
    /sprites/; a file in trees/ uses a relative path). embed: no page title
    (the web app shows its own). drops: load_obtained(), for "obtained from"
    in the details of items nobody crafts; shops: load_shops(), "sold by"."""
    items = graph(item, recipes, depth, sprite_base, drops, shops)
    used = {r["station"] for it in items.values() for r in it["recipes"]}
    stations = {st: [u for n in station_names(st)[:2] if (u := icon_url(n, sprite_base))] for st in used}
    data = {"root": item, "amount": amount, "depth": depth, "items": items, "stations": stations}
    blob = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")  # can't end the <script> early
    title = html.escape(item)
    return (f"<!doctype html><html><head><meta charset='utf-8'><title>{title} crafting tree</title>"
            f"<meta name='viewport' content='width=device-width, initial-scale=1'>"
            f"<style>{CSS}</style></head><body{' class=embed' if embed else ''}><h1>{title}: crafting tree</h1>"
            f"<div class='toolbar float'><button id='zo' title='zoom out'>−</button><button id='fit'>Fit</button>"
            f"<button id='zi' title='zoom in'>+</button><span id='pct'></span>"
            f"<button id='reset' title='forget what you have, open all branches, first recipes'>Reset</button>"
            f"<span class='hint'>drag to move · scroll or pinch to zoom · tap an item for details</span></div>"
            f"<div id='viewport'><div id='canvas'></div></div>"
            f"<div id='panel' class='float' hidden></div>"
            f"<div class='raw float'><h2>Raw materials still needed</h2><div id='rawlist'></div></div>"
            f"<div class='credit'>Recipes and sprites: Terraria Wiki (terraria.wiki.gg), CC BY-NC-SA 4.0; "
            f"game art © Re-Logic.</div>"
            f"<script type='application/json' id='data'>{blob}</script>"
            f"<script>{SCRIPT}</script></body></html>")




def item_id_names(texts):
    """Every item name in the wiki's "Item IDs" page (its chunks' texts):
    rows "463 | Chest Statue | ChestStatue"; a note in brackets is dropped."""
    return {re.sub(r"\s*\(.*\)$", "", m[1]) for t in texts
            for m in re.finditer(r"^\d+ \| ([^|\n]+?) \|", t, re.M)}


class ItemFinder:
    """Finds the items with a crafting tree that a text names.

    A name only counts as a whole word (plural allowed: "Iron Bars"), and a
    longer known name wins over one inside it: "Iron Bar" over "Bar", and
    "Honeyed Goggles" over "Goggles" even though Honeyed Goggles has no
    recipe. Known names = every recipe's result and ingredients plus
    `other_names` (the API gives the index's page titles and the Item IDs
    page's names: "Chest Statue", "Meowmere Minecart")."""

    def __init__(self, recipes, other_names=()):
        self.items = {k for k in recipes if crafting_recipes(k, recipes)}
        known = set(self.items) | set(other_names)
        known |= {i["item"] for rs in recipes.values() for r in rs for i in r["ingredients"]}
        longest_first = sorted((n for n in known if n), key=len, reverse=True)
        body = (r"(?<![\w'-])(" + "|".join(map(re.escape, longest_first)) + r")(?:e?s)?(?![\w'-])"
                if longest_first else r"(?!)")
        self._exact, self._folded = re.compile(body), re.compile(body, re.I)
        self._lower = {n.lower(): n for n in self.items}

    def mentions(self, text, ignore_case=False):
        """(start, end, item) for each item with a tree that `text` names.
        Case-sensitive by default: answers write item names capitalised, so
        "a chest of drawers" doesn't name the Chest; questions are typed in
        any case (ignore_case=True)."""
        out = []
        for m in (self._folded if ignore_case else self._exact).finditer(text):
            name = self._lower.get(m[1].lower()) if ignore_case else m[1]
            if name in self.items:
                out.append((m.start(), m.end(), name))
        return out

    def named(self, text, ignore_case=False):
        """The items with a tree that `text` names, in order of first mention."""
        return list(dict.fromkeys(name for _, _, name in self.mentions(text, ignore_case)))


def find_item(name, recipes):
    """The item as the wiki names it (case-insensitive match)."""
    if name in recipes:
        return name
    lower = {k.lower(): k for k in recipes}
    return lower.get(name.lower(), name)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("item", help='an item name as on the wiki, e.g. "Zenith"')
    ap.add_argument("--depth", type=int, default=MAX_DEPTH, help=f"levels to expand (default {MAX_DEPTH})")
    ap.add_argument("--amount", type=int, default=1, help="how many to make (default 1)")
    ap.add_argument("--out", type=Path, help="HTML file to write (default trees/<item>.html)")
    ap.add_argument("--no-html", action="store_true", help="print the text tree only")
    args = ap.parse_args()

    recipes = load_recipes()
    item = find_item(args.item, recipes)
    if not crafting_recipes(item, recipes):
        raise SystemExit(f"no crafting recipe for {item!r} in {FACTS.name}")
    tree = build(item, recipes, args.amount, args.depth)
    print("\n".join(as_text(tree)))
    print("\nraw materials: " + ", ".join(f"{k} ×{v}" for k, v in
                                          sorted(raw_materials(tree).items(), key=lambda kv: (-kv[1], kv[0]))))
    if not args.no_html:
        out = args.out or OUT_DIR / f"{page_of(item).replace('/', '_')}.html"
        out.parent.mkdir(parents=True, exist_ok=True)
        base = Path(os.path.relpath(SPRITES_DIR, out.resolve().parent)).as_posix() + "/"
        out.write_text(as_html(item, recipes, args.amount, args.depth, base, drops=load_obtained(), shops=load_shops()),
                       encoding="utf-8")
        print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
