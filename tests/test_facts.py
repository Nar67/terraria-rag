"""facts.py on small HTML snippets copied from the real wiki markup
(King Slime, Mothron, Eye of Cthulhu, Wooden Arrow, Recipes/Work Bench)."""
import pytest
from bs4 import BeautifulSoup

from terraria_rag.facts import MODES, mode_values, modes_of, parse_page


@pytest.mark.parametrize("classes, modes", [
    (["m-normal", "m-journey"], {"classic"}),
    (["m-expert-master"], {"expert", "master"}),
    (["m-normal-expert-master"], set(MODES)),
    (["m-all"], set(MODES)),
    (["mode-exclusive", "expert"], set()),  # styling class, not a mode marker
])
def test_modes_of(classes, modes):
    assert modes_of(classes) == modes


@pytest.mark.parametrize("cell, values", [
    # one value per mode, the Expert/Master ones wrapped in links (Mothron Wings)
    ('<td><span class="mode-content"><span class="m-normal m-journey">5%</span>'
     '<span class="m-expert-master"><a href="/wiki/Expert_Mode"><span class="mode-exclusive expert">9.75%</span></a>'
     '</span></span></td>', {"classic": "5%", "expert": "9.75%", "master": "9.75%"}),
    # no mode markers: same everywhere
    ("<td>10%</td>", {"classic": "10%", "expert": "10%", "master": "10%"}),
    # phase thresholds stay together per mode (Eye of Cthulhu, second form)
    ('<td><span class="m-normal">1400/2800</span><span class="m-expert">2366/3640</span>'
     '<span class="m-master">3016/4641</span></td>', {"classic": "1400/2800", "expert": "2366/3640", "master": "3016/4641"}),
])
def test_mode_values(cell, values):
    assert mode_values(BeautifulSoup(cell, "lxml").td) == values


NPC = """<div class="infobox npc modesbox"><div class="title">Mothron Hardmode exclusive</div>
<div class="section statistics"><table class="stat">
 <tr><th>Type</th><td><div class="tags"><span class="tag"><a>Boss</a></span></div></td></tr>
 <tr><th>Max Life</th><td><span class="npcstat"><span class="m-normal m-journey">6000</span>
   <span class="m-expert">12000</span><span class="m-master">18000</span></span></td></tr>
 <tr><th>Defense</th><td><span class="npcstat"><span class="m-all">50</span></span></td></tr>
</table></div>
<ul class="drops items">
 <li><strong>Item</strong><strong>Rate</strong></li>
 <li class="m-normal"><div><span class="i"><a title="Broken Hero Sword">Broken Hero Sword</a></span></div><div>25%</div></li>
 <li class="groupstart caption m-normal">One of the following 2 items will be dropped<sup class="reference">[1]</sup></li>
 <li class="m-normal group"><div><span class="i"><a title="Moth Wings">Moth Wings</a></span></div><div>50%</div></li>
 <li class="groupend m-normal"></li>
 <li><div><span class="i"><a title="Luminite">Luminite</a> (70–90)</span></div><div>100%</div></li>
 <li class="lootstart m-expert-master"></li>
 <li class="m-expert-master loot"><div><span class="i"><a title="Gravity Globe">Gravity Globe</a></span></div><div>100%</div></li>
 <li class="m-master"><div><span class="i"><a title="Badger's Hat">Badger's Hat</a> (when defeated on the same day)</span></div><div>100%</div></li>
</ul></div>"""


def test_parse_npc():
    npc = parse_page(NPC, "Mothron")["npcs"][0]
    assert npc["name"] == "Mothron" and npc["hardmode_only"]
    assert npc["tags"]["Type"] == ["Boss"]
    assert npc["stats"]["Max Life"] == {"classic": "6000", "expert": "12000", "master": "18000"}
    assert npc["stats"]["Defense"] == {m: "50" for m in MODES}
    drops = {d["item"]: d for d in npc["drops"]}
    assert drops["Broken Hero Sword"]["rate"] == {"classic": "25%"}       # Classic only
    assert drops["Moth Wings"]["group"].startswith("One of the following 2")  # footnote [1] removed
    assert drops["Luminite"]["quantity"] == "70–90" and drops["Luminite"]["group"] is None
    assert drops["Gravity Globe"]["from_treasure_bag"]
    assert drops["Badger's Hat"]["condition"] == "when defeated on the same day"
    assert drops["Badger's Hat"]["rate"] == {"master": "100%"}


RECIPES = """<table class="recipes">
 <tr><th class="result">Result</th><th class="ingredients">Ingredients</th><th class="station">Crafting station</th></tr>
 <tr><td class="result" rowspan="2"><span class="eico"><a title="Desktop version">only:</a></span>
   <span class="i"><a title="Wooden Arrow">Wooden Arrow</a></span><span class="am">25</span></td>
   <td class="ingredients"><ul><li><span class="i"><a title="Wood">Wood</a></span></li>
   <li><span class="i"><a title="Stone Block">Stone Block</a></span></li></ul></td>
   <td class="station" rowspan="2">Work Bench</td></tr>
 <tr><td class="ingredients"><ul><li><span class="i"><a title="Lens">Lens</a></span><span class="am">6</span></li></ul></td></tr>
</table>"""


def test_parse_recipes_with_rowspan_and_version_note():
    recipes = parse_page(RECIPES, "Wooden_Arrow")["recipes"]
    assert [(r["result"], r["amount"], r["station"]) for r in recipes] == [("Wooden Arrow", "25", "Work Bench")] * 2
    assert recipes[1]["ingredients"] == [{"item": "Lens", "amount": "6"}]  # second row inherits result + station


def _cell(col, name, rowspan=1):
    span = f' rowspan="{rowspan}"' if rowspan > 1 else ""
    inner = f'<ul><li><span class="i"><a title="{name}">{name}</a></span></li></ul>' if col == "ingredients" \
        else f'<span class="i"><a title="{name}">{name}</a></span>'
    return f'<td class="{col}"{span}>{inner}</td>'


def test_parse_recipes_station_spans_follow_each_other():
    """Two stations each shared by two rows: the second span starts where the
    first ends, and a row after both has its own station."""
    rows = [
        _cell("result", "A") + _cell("ingredients", "Wood") + _cell("station", "Work Bench", 2),
        _cell("result", "B") + _cell("ingredients", "Wood"),
        _cell("result", "C") + _cell("ingredients", "Iron Bar") + _cell("station", "Iron Anvil", 2),
        _cell("result", "D") + _cell("ingredients", "Iron Bar"),
        _cell("result", "E") + _cell("ingredients", "Gel"),          # no station cell after a span
        _cell("result", "F") + _cell("ingredients", "Gel") + _cell("station", "Furnace", 3),
        _cell("result", "G") + _cell("ingredients", "Gel"),
        _cell("result", "H"),                                          # no ingredients: not a recipe
    ]
    html = '<table class="recipes"><tr><th>Result</th><th>Ingredients</th><th>Station</th></tr>' + \
        "".join(f"<tr>{r}</tr>" for r in rows) + "</table>"
    recipes = parse_page(html, "Test")["recipes"]
    assert [(r["result"], r["station"]) for r in recipes] == [
        ("A", "Work Bench"), ("B", "Work Bench"), ("C", "Iron Anvil"), ("D", "Iron Anvil"),
        ("E", ""), ("F", "Furnace"), ("G", "Furnace")]


def test_item_names_without_a_link():
    """Cells as on the wiki's list pages (Bathtubs, Dungeon_Bricks, Buckets):
    the item's name only as a span title, next to a version mark, an amount,
    a version note that links elsewhere, or an "Internal Item ID" link."""
    from bs4 import BeautifulSoup

    from terraria_rag.facts import link_name
    cells = [
        '<td class="result"><span class="i"><img alt="Aetherium Bathtub"/><span><span title="Aetherium Bathtub">'
        'Aetherium Bathtub</span><span class="eico s" title="Desktop, Console and Mobile versions"><span>'
        '(Desktop, Console and Mobile versions)</span></span><span class="id">Internal <a title="Item IDs">Item ID'
        '</a>: 5548</span></span></span></td>',
        '<td class="result"><span class="i"><img alt="Blue Brick"/><span><span title="Blue Brick">Blue Brick</span>'
        '</span></span><span class="am">5</span></td>',
        '<td class="result"><div class="version-note"><a title="Desktop version"><img alt="Desktop version"/></a> '
        'only:</div><span class="i"><img alt="Empty Bucket"/><span><span title="Empty Bucket">Empty Bucket</span>'
        '</span></span></td>',
        '<td class="result">Some Item<span class="am">3</span><span class="eico">(Mobile version)</span></td>',
    ]
    names = [link_name(BeautifulSoup(c, "lxml").td) for c in cells]
    assert names == ["Aetherium Bathtub", "Blue Brick", "Empty Bucket", "Some Item"]


def test_station_from_listing_page():
    table = """<table class="recipes"><tr><th>Result</th><th>Ingredients</th></tr>
      <tr><td class="result"><span class="i"><a title="Chair">Chair</a></span></td>
      <td class="ingredients"><ul><li><span class="i"><a title="Wood">Wood</a></span><span class="am">4</span></li></ul></td></tr></table>"""
    assert parse_page(table, "Recipes%2FWork_Bench")["recipes"][0]["station"] == "Work Bench"


import json  # noqa: E402

from terraria_rag.facts import FactBook, asked_mode  # noqa: E402

BOSS = {"name": "King Slime", "page": "King_Slime", "url": "u", "hardmode_only": False,
        "tags": {"Type": ["Boss"]}, "coins": {},
        "stats": {"Max Life": {"classic": "2000", "expert": "2800", "master": "3570"}, "Hurt": {}},
        "drops": [{"item": "Solidifier", "quantity": "1", "condition": None, "rate": {"classic": "100%"},
                   "group": None, "from_treasure_bag": False},
                  {"item": "Royal Gel", "quantity": "1", "condition": None, "rate": {"expert": "100%", "master": "100%"},
                   "group": None, "from_treasure_bag": True}]}
GUIDE_COPY = {**BOSS, "page": "Guide:King_Slime_strategies"}
RECIPE = {"result": "Suspicious Looking Eye", "amount": "1", "ingredients": [{"item": "Lens", "amount": "6"}],
          "station": "Demon Altar or Crimson Altar", "versions": None, "page": "Lens", "url": "u"}


@pytest.fixture
def book(tmp_path):
    path = tmp_path / "facts.json"
    bosses = [{"name": n, "stage": st, "order": i, "page": n.replace(" ", "_"), "url": "u", "optional": opt,
               "optional_quote": f"Fighting {n} is not required for game progression." if opt else None,
               "aftermath": [f"- {n} unlocks something."]}
              for i, (n, st, opt) in enumerate([("King Slime", "Pre-Hardmode bosses", True),
                                                ("Skeletron", "Pre-Hardmode bosses", False),
                                                ("Queen Slime", "Hardmode bosses", True),
                                                ("Plantera", "Hardmode bosses", False)])]
    path.write_text(json.dumps({"npcs": [BOSS, GUIDE_COPY], "recipes": [RECIPE], "bosses": bosses}))
    return FactBook(path)


@pytest.mark.parametrize("question, ids", [
    ("What does King Slime drop in Expert Mode?", ["facts:drops:King Slime"]),
    ("what does kingslime drop", ["facts:drops:King Slime"]),           # written as one word
    ("How much health does King Slime have?", ["facts:stats:King Slime"]),
    ("How do I make a Suspicious Looking Eye?", ["facts:recipe:Suspicious Looking Eye"]),
    ("How do I craft Suspicious Looking Eyes?", ["facts:recipe:Suspicious Looking Eye"]),  # plural
    ("How do I beat King Slime?", []),                                   # no drops/stats/crafting word
    ("What does the Wall of Flesh drop?", []),                           # no facts for it
    # what comes after a boss: its unlocks and next bosses, and its loot (§54)
    ("What happens after I beat King Slime?", ["facts:progression:King Slime", "facts:drops:King Slime"]),
])
def test_for_question(book, question, ids):
    assert [s["id"] for s in book.for_question(question)] == ids


def test_fact_text(book):
    drops = book.drops("King Slime", "expert")["text"]
    assert "Royal Gel 100% [in the Treasure Bag]" in drops and "Solidifier" not in drops  # Classic only
    assert drops.count("King Slime drops") == 1                    # the guide's copy of the infobox is skipped
    stats = book.stats("king slime")["text"]
    assert "2000 / 2800 / 3570 (Classic / Expert / Master)" in stats and "Hurt" not in stats
    expert = book.stats("king slime", "expert")["text"]  # one mode: its values, labelled as that mode
    assert "Stats in Expert Mode:\n- Max Life: 2800" in expert
    assert "Lens ×6 at Demon Altar or Crimson Altar" in book.recipe("Suspicious Looking Eye")["text"]


@pytest.mark.parametrize("value, shown", [
    ("21000/42000", "42000 (this form starts when health falls to 21000)"),  # a later boss form
    ("3640", "3640"), ("", ""), (None, None),
])
def test_form_life(value, shown):
    from terraria_rag.facts import _form_life
    assert _form_life(value) == shown


@pytest.mark.parametrize("question, mode", [
    ("King Slime drops in Expert Mode", "expert"), ("master mode health", "master"),
    ("expert or master?", None), ("what does it drop", None),
])
def test_asked_mode(question, mode):
    assert asked_mode(question) == mode


from terraria_rag.facts import parse_conditions  # noqa: E402

PAGE_MD = """# Nurse

Source: https://terraria.wiki.gg/wiki/Nurse
License: CC BY-NC-SA 4.0

Infobox: Nurse
[Statistics]
Type: NPC
Environment: Valid house
- Some drop: 100%

The Nurse is an NPC who will move in once the following criteria have been met:
- There is an available vacant house.
- The player's maximum health is greater than 100.

## Spawn conditions
- Only after the Merchant is present.

## Notes
- She will not move in if the house is in an evil biome.
- Healing costs 1 Copper per health.
"""


def test_parse_conditions():
    c = parse_conditions(PAGE_MD, "Nurse")
    assert "will move in once" in c["intro"] and "greater than 100" in c["intro"]  # the list after the intro
    assert "Some drop" not in c["intro"] and "Type: NPC" not in c["intro"]       # infobox lines left out
    assert [s["heading"] for s in c["sections"]] == ["Spawn conditions"]
    assert c["notes"] == ["- She will not move in if the house is in an evil biome."]  # healing tip left out
    assert c["sections"][0]["text"] == "- Only after the Merchant is present."
    assert "Merchant" not in c["intro"] and "Spawn conditions" not in c["intro"]


def test_parse_conditions_section_keeps_its_subsections_and_stops_at_the_next():
    md = ("# X\n\nIntro.\n\n## Spawn\nOnly at night.\n### In Hardmode\nAlso in the day.\n"
          "## Behavior\nIt flies.\n")
    c = parse_conditions(md, "X")
    assert c["sections"] == [{"heading": "Spawn", "text": "Only at night.\n### In Hardmode\nAlso in the day."}]


def test_parse_conditions_leaves_out_stat_lines_outside_the_infobox():
    md = "# X\n\n[Statistics]\n\nType: Enemy\n\nX only appears at night.\n"
    assert parse_conditions(md, "X")["intro"] == "X only appears at night."


def test_parse_conditions_intro_without_a_title():
    assert parse_conditions("X only appears at night.\n", "X")["intro"] == "X only appears at night."


def test_parse_conditions_special_rules_take_the_next_13_indented_lines():
    rules = [f"  - rule {n}" for n in range(1, 16)]
    md = "\n".join(["# X", "", "- other list", "  - not a rule",
                     "- X has special spawning restrictions:"] + rules)
    special = parse_conditions(md, "X")["special_rules"].splitlines()
    assert special == ["- X has special spawning restrictions:"] + rules[:13]


def test_parse_conditions_special_rules_from_an_indented_line():
    md = "# X\n\n- Spawning:\n  - X can only spawn if it rains.\n  - and at night.\n"
    assert parse_conditions(md, "X")["special_rules"] == "- X can only spawn if it rains.\n  - and at night."


def test_parse_conditions_notes_need_a_condition_and_spawning():
    md = ("# X\n\n## Notes\n- It cannot be sold.\n- It only spawns at night.\n"
          "- It spawns in groups.\n")
    assert parse_conditions(md, "X")["notes"] == ["- It only spawns at night."]


@pytest.mark.parametrize("md, kept", [
    ("# X\n\n## Spawn\nOnly at night.\n", True),                         # a section only
    ("# X\n\n## Trivia\n- X can only spawn if it rains.\n", True),       # special rules only
    ("# X\n\n## Notes\n- It only spawns at night.\n", True),             # a note only
    ("# X\n\n## Trivia\n- Named after a cat.\n", False),                 # nothing about spawning
])
def test_parse_conditions_none_without_any_condition(md, kept):
    assert (parse_conditions(md, "X") is not None) is kept


@pytest.mark.parametrize("question, wanted", [
    ("Where does King Slime spawn?", True),
    ("What comes after King Slime?", False),     # progression, not spawning
    ("How do I beat King Slime?", False),
])
def test_conditions_trigger(book, question, wanted):
    assert any(s["id"].startswith("facts:conditions") for s in book.for_question(question)) is wanted


from terraria_rag.facts import parse_bosses  # noqa: E402


def test_parse_bosses(tmp_path):
    (tmp_path / "Bosses.md").write_text("## Pre-Hardmode bosses\n### King Slime\n### Skeletron\n## Hardmode bosses\n### The Twins\n## Notes\n### Not a boss\n")
    (tmp_path / "King_Slime.md").write_text("Fighting King Slime is not required for game progression, but fun.\n## Aftermath\n- Slime Rain can drop items.\n## Notes\n- x\n")
    (tmp_path / "Skeletron.md").write_text("Skeletron guards the Dungeon.\n## Aftermath\n- The Dungeon opens.\n")
    (tmp_path / "Mechanical_bosses.md").write_text("## Aftermath\n### One boss defeated\n- Steampunker moves in.\n")
    bosses = {b["name"]: b for b in parse_bosses(tmp_path)}
    assert list(bosses) == ["King Slime", "Skeletron", "The Twins"]           # "Notes" isn't a stage
    assert bosses["King Slime"]["optional"] and not bosses["Skeletron"]["optional"]
    assert bosses["King Slime"]["optional_quote"].startswith("Fighting King Slime is not required")
    assert bosses["Skeletron"]["aftermath"] == ["- The Dungeon opens."]
    assert bosses["The Twins"]["aftermath"] == ["One boss defeated", "- Steampunker moves in."]  # shared page


@pytest.mark.parametrize("question, ids", [
    ("Which Hardmode bosses are optional?", ["facts:boss list:Bosses (hardmode)"]),
    ("What are the optional bosses in pre-Hardmode?", ["facts:boss list:Bosses (pre-hardmode)"]),
    ("What should I do after beating Skeletron?", ["facts:progression:Skeletron"]),
    ("I beat King Slime, what should I do next?", ["facts:progression:King Slime"]),
    ("Do I have to fight Queen Slime to progress?", ["facts:progression:Queen Slime"]),
    ("I killed all three bosses but Plantera won't come, why?", []),   # troubleshooting, not progression
])
def test_progression_and_boss_list_triggers(book, question, ids):
    got = [s["id"] for s in book.for_question(question) if "progression" in s["id"] or "boss list" in s["id"]]
    assert got == ids


def test_boss_list_and_progression_text(book):
    hardmode = book.boss_list("hardmode")["text"]
    assert "Queen Slime: optional (\"Fighting Queen Slime is not required" in hardmode
    assert "Plantera: on the main path" in hardmode and "King Slime" not in hardmode
    after = book.progression("Skeletron")["text"]
    assert "- Skeletron unlocks something." in after and "- Queen Slime (Hardmode, optional)" in after


def test_compact_drops_lists_each_item_once(book):
    text = book.drops("King Slime", compact=True)["text"]
    lines = [l for l in text.splitlines() if l.startswith("- ")]
    names = [l[2:].split(":")[0] for l in lines]
    assert len(names) == len(set(names))                  # each item once
    assert "(chance per difficulty" in text
    full = book.drops("King Slime")["text"]
    assert len(text) < len(full)
    assert book.drops("King Slime", "expert", compact=True)["text"] == book.drops("King Slime", "expert")["text"]  # a mode: unchanged


def test_drops_questions_keep_the_full_format(book):
    # compact drops are for progression answers only (§54); drops questions
    # (fast lookups) were measured with the full per-difficulty lists
    text = {s["id"]: s["text"] for s in book.for_question("What does King Slime drop?")}["facts:drops:King Slime"]
    assert "(per difficulty)" in text and "chance per difficulty" not in text
    prog = {s["id"]: s["text"] for s in book.for_question("What happens after I beat King Slime?")}["facts:drops:King Slime"]
    assert "chance per difficulty" in prog


OBTAINED = """<div class="drop infobox modesbox"><div class="title"><img alt="Obtained from"> Obtained from</div>
<table class="drop-noncustom"><tbody>
<tr><th>Entity</th><th>Qty.</th><th>Rate</th></tr>
<tr><td><s><span class="eil">Gold Chest (Dungeon)</span></s><span class="i entity-img"><a href="/wiki/Gold_Chest" title="Gold Chest"><img alt="Gold Chest"></a>
  <span><span><a href="/wiki/Gold_Chest" title="Gold Chest">Gold Chest<br><span class="note-text">(Dungeon)</span></a></span></span></span></td>
  <td>1</td><td><span class="chance">1/7 (14.29%)</span></td></tr>
<tr><td><span class="i entity-img"><span><span><a href="/wiki/Slimes" title="Slimes">Hell Slime</a></span></span></span></td>
  <td>3–13</td><td><span class="m-normal">25%</span><span class="m-expert-master">43.75%</span></td></tr>
<tr class="m-master"><td><span class="i entity-img"><a href="/wiki/Bag" title="Bag">Treasure Bag</a></span></td><td>1</td><td>100%</td></tr>
</tbody></table>
<table><tr><th>Entity</th><th>Special drop</th><th>Rate</th></tr>
<tr><td><span class="i entity-img"><a href="/wiki/Sand_Sharks" title="Sand Sharks">Bone Biter</a></span></td><td>Shark Fin</td><td>12.5%</td></tr></table>
</div>"""


def test_parse_obtained_from_box():
    rows = parse_page(f"<html><body>{OBTAINED}</body></html>", "Muramasa")["sources"]
    assert [(r["entity"], r["note"], r["href"], r["quantity"]) for r in rows] == [
        ("Gold Chest", "Dungeon", "/wiki/Gold_Chest", "1"),   # the visible name, its note apart
        ("Hell Slime", None, "/wiki/Slimes", "3–13"),          # not the link title ("Slimes")
        ("Treasure Bag", None, "/wiki/Bag", "1"),
        ("Bone Biter", None, "/wiki/Sand_Sharks", None)]       # "Special drop" table: no quantity
    assert rows[0]["rate"] == {m: "1/7 (14.29%)" for m in MODES}
    assert rows[1]["rate"] == {"classic": "25%", "expert": "43.75%", "master": "43.75%"}
    assert rows[2]["rate"] == {"master": "100%"}               # a Master-only row



def test_parse_shops():
    html = """<h2>Items sold <span>[ edit ]</span></h2><table class="terraria"><tr><th>Item</th><th>Cost</th><th>Availability</th></tr>
    <tr><td><span class="i"><a href="/wiki/Rocket_Boots" title="Rocket Boots">Rocket Boots</a></span></td>
        <td><span class="coin"><span class="gc">5<span class="t"> Gold</span></span></span></td><td>Always available.</td></tr></table>
    <h3>Rare</h3><table><tr><th>Item</th><th>Cost</th><th>Availability</th></tr>
    <tr><td><span class="i"><a title="Katana">Katana</a></span></td><td>4 Gold</td><td>\u200c</td></tr></table>
    <table><tr><th>Name</th><th>Cost</th></tr><tr><td>not a shop</td><td>1</td></tr></table>"""
    rows = parse_page(f"<html><body>{html}</body></html>", "Goblin_Tinkerer")["shops"]
    assert rows == [
        {"item": "Rocket Boots", "seller": "Goblin Tinkerer", "cost": "5 Gold", "availability": "Always available.", "section": None},
        {"item": "Katana", "seller": "Goblin Tinkerer", "cost": "4 Gold", "availability": None, "section": "Rare"}]
