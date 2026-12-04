from terraria_rag.trees import as_text, build, crafting_recipes, raw_materials


def recipe(result, ingredients, station="Work Bench", amount="1", page=None):
    return {"result": result, "amount": amount, "station": station, "versions": None,
            "page": page or result.replace(" ", "_"),
            "ingredients": [{"item": i, "amount": str(n)} for i, n in ingredients]}


RECIPES = {
    "Sword": [recipe("Sword", [("Bar", 2), ("Gem", 1)], "Anvil")],
    "Bar": [recipe("Bar", [("Ore", 3)], "Furnace"),
            recipe("Bar", [("Fence", 4)], "Anvil", page="Fence"),   # reverse craft: Fence is made from Bar
            recipe("Bar", [("Other Bar", 1)], "Shimmer")],           # not crafting
    "Fence": [recipe("Fence", [("Bar", 1)], "Anvil", amount="4")],
    "Torch": [recipe("Torch", [("Gel", 1), ("Wood", 1)], "By Hand", amount="3")],
}


def test_crafting_recipes_skip_shimmer_and_reverse_crafts():
    assert [r["ingredients"][0]["item"] for r in crafting_recipes("Bar", RECIPES)] == ["Ore"]


def test_build_multiplies_amounts_down_the_tree():
    tree = build("Sword", RECIPES, amount=2)
    assert tree["station"] == "Anvil" and [c["item"] for c in tree["children"]] == ["Bar", "Gem"]
    bar = tree["children"][0]
    assert bar["amount"] == 4 and bar["children"][0] == {
        "item": "Ore", "amount": 12, "station": None, "alternatives": 0, "children": []}
    assert raw_materials(tree) == {"Ore": 12, "Gem": 2}


def test_batches_round_up():
    """3 Torches per craft: 4 Torches need 2 crafts."""
    assert raw_materials(build("Torch", RECIPES, amount=4)) == {"Gel": 2, "Wood": 2}


def test_depth_limit_and_text():
    tree = build("Sword", RECIPES, depth=1)
    assert tree["children"][0]["children"] == []  # Bar not expanded
    assert as_text(tree)[0].startswith("Sword ×1   [Anvil]")


def test_graph_keeps_alternatives_and_stops_at_depth():
    from terraria_rag.trees import graph
    recipes = {**RECIPES, "Gem": [recipe("Gem", [("Dust", 5)], "Furnace"), recipe("Gem", [("Shard", 2)], "Anvil")]}
    g = graph("Sword", recipes)
    assert [r["ingredients"] for r in g["Gem"]["recipes"]] == [[["Dust", 5]], [["Shard", 2]]]
    assert "Dust" in g and "Shard" in g and g["Ore"]["recipes"] == []
    assert "Bar" in graph("Sword", recipes, depth=1) and graph("Sword", recipes, depth=1)["Bar"]["recipes"] == []


def test_page_embeds_the_data_safely():
    import json
    import re
    from terraria_rag.trees import as_html
    page = as_html("Sword", {**RECIPES, "Sword": [recipe("Sword", [("</script><b>x", 1)], "Anvil")]})
    blob = re.search(r"<script type='application/json' id='data'>(.*?)</script>", page, re.S)[1]
    assert json.loads(blob)["root"] == "Sword" and "</script><b>" not in blob


def test_item_finder_whole_words_longest_known_name_first():
    from terraria_rag.trees import ItemFinder
    recipes = {**RECIPES, "Iron Bar": [recipe("Iron Bar", [("Ore", 3)], "Furnace")],
               "Music Box (Jungle)": [recipe("Music Box (Jungle)", [("Gel", 1)])]}
    find = ItemFinder(recipes, other_names=["Sword Statue"])
    text = "Use 2 Iron Bars and a Bar, not a Barrel; then a Sword, a Sword Statue (Sword again)."
    assert find.named(text) == ["Iron Bar", "Bar", "Sword"]
    assert [(text[s:e], n) for s, e, n in find.mentions(text)][:2] == [("Iron Bars", "Iron Bar"), ("Bar", "Bar")]
    assert len(find.mentions(text)) == 4                                 # the Sword Statue isn't the Sword
    assert find.named("how do i make a sword") == []                    # answers: case-sensitive
    assert find.named("how do i make a sword", ignore_case=True) == ["Sword"]
    assert find.named("Ore and Torch") == ["Torch"]                     # Ore has no recipe
    assert find.named("a Music Box (Jungle) or a Torch") == ["Music Box (Jungle)", "Torch"]


def test_item_id_names():
    from terraria_rag.trees import item_id_names
    text = "Item IDs > ID list\nID | Name | Internal name\n463 | Chest Statue | ChestStatue\n6171 | Bejeweled Staff (unobtainable) | B\n"
    assert item_id_names([text]) == {"Chest Statue", "Bejeweled Staff"}


def test_icons_point_at_saved_sprites_only(tmp_path, monkeypatch):
    from terraria_rag import trees
    monkeypatch.setattr(trees, "SPRITES_DIR", tmp_path)
    monkeypatch.setattr(trees, "_ICONS", {"Soul of Fright": "https://w/images/Soul_of_Fright.gif",
                                          "Night's Edge": "https://w/images/Night%27s_Edge.png",
                                          "Any Wood": None})
    (tmp_path / "Night's_Edge.png").write_bytes(b"png")
    assert trees.sprite_file("Night's Edge") == "Night's_Edge.png"          # %-encoding undone
    assert trees.icon_url("Night's Edge") == "/sprites/Night%27s_Edge.png"
    assert trees.icon_url("Night's Edge", "../index/sprites/") == "../index/sprites/Night%27s_Edge.png"
    assert trees.icon_url("Soul of Fright") is None                         # not saved: no hotlink
    assert trees.icon_url("Any Wood") is None and trees.sprite_file("Any Wood") is None


def test_sprites_todo_skips_saved_and_missing(tmp_path, monkeypatch):
    from terraria_rag import sprites
    monkeypatch.setattr(sprites, "SPRITES_DIR", tmp_path)
    urls = {"Sword": "https://w/images/Sword.png", "Bar": "https://w/images/Bar.png",
            "Ore": "https://w/images/Ore.png", "Gem": "https://w/images/Gem.png", "Gel": None}
    monkeypatch.setattr(sprites, "wiki_icon_url", urls.get)
    monkeypatch.setattr(sprites, "sprite_file", lambda i: urls[i] and urls[i].rsplit("/", 1)[1])
    (tmp_path / "Bar.png").write_bytes(b"png")
    assert sprites.wanted_items({"Sword": RECIPES["Sword"], "Bar": [recipe("Bar", [("Ore", 3)])]}) == \
        ["Anvil", "Bar", "Gem", "Ore", "Sword", "Work Bench"]   # stations too, for their sprites
    assert sprites.todo(["Sword", "Bar", "Ore", "Gem", "Gel"], {"Gem.png"}) == [
        ("Ore.png", "https://w/images/Ore.png"), ("Sword.png", "https://w/images/Sword.png")]


def test_drops_say_who_drops_an_uncrafted_item(tmp_path):
    import json
    from terraria_rag.trees import graph, load_drops
    facts = tmp_path / "facts.json"
    row = lambda item, rate, bag=False, q="1": {"item": item, "quantity": q, "condition": None, "rate": rate,
                                               "group": None, "from_treasure_bag": bag}
    facts.write_text(json.dumps({"npcs": [
        {"name": "Mothron", "url": "https://w/Guide:Solar_Eclipse", "drops": [
            row("Ore", {"classic": "25% (Desktop, Console and Mobile versions)", "expert": "43.75%"}),
            row("Ore", {"classic": "50%"}),                        # an older version's row: dropped
            row("Ore", {"expert": "100%"}, bag=True, q="2-3")]},   # its Treasure Bag: kept, marked
        {"name": "Demon Eye", "url": "u", "drops": [row("Ore", {"classic": "33%"}), row("Gem", {"classic": "5%"})]},
    ]}))
    drops = load_drops(facts)
    assert [(d["source"], d["bag"], d["rate"].get("classic")) for d in drops["Ore"]] == [
        ("Mothron", True, None), ("Mothron", False, "25%"), ("Demon Eye", False, "33%")]   # best chance first (43.75 > 33)
    assert drops["Ore"][1]["rate"] == {"classic": "25%", "expert": "43.75%"}             # platform note cut
    assert drops["Ore"][1]["url"].endswith("/wiki/Mothron")                               # its own page
    items = graph("Sword", RECIPES, drops=drops)
    assert items["Ore"]["drops"][0]["source"] == "Mothron" and items["Ore"]["more_drops"] == 0
    assert "drops" not in items["Bar"]                     # crafted: its recipe says how to get it
    assert "drops" not in items["Gem"] or items["Gem"]["drops"][0]["rate"] == {"classic": "5%"}


def test_rate_percent_and_station_names():
    from terraria_rag.trees import _percent, station_names
    assert _percent("1/7 (14.29%)") == 14.29 and _percent("25%") == 25 and _percent("1/4") == 25 and _percent("?") == 0
    assert station_names("Iron Anvil or Lead Anvil") == ["Iron Anvil", "Lead Anvil"]
    assert station_names("Heavy Assembler (Desktop, Console and Mobile versions) and Ecto Mist") == ["Heavy Assembler", "Ecto Mist"]
    assert station_names("Pre-Hardmode Anvil") == ["Iron Anvil"] and station_names("By Hand") == []


def test_obtained_prefers_the_items_own_page(tmp_path):
    import json
    from terraria_rag.trees import load_obtained
    facts = tmp_path / "facts.json"
    facts.write_text(json.dumps({
        "npcs": [{"name": "Demon Eye", "url": "u", "drops": [
            {"item": "Lens", "quantity": "1", "condition": None, "rate": {"classic": "33%"}, "group": None,
             "from_treasure_bag": False},
            {"item": "Muramasa", "quantity": "1", "condition": None, "rate": {"classic": "1%"}, "group": None,
             "from_treasure_bag": False}]}],
        "sources": {"Muramasa": [
            {"entity": "Golden Lock Box", "note": None, "href": "/wiki/Golden_Lock_Box", "quantity": "1",
             "rate": {"classic": "1/8 (12.5%)"}},
            {"entity": "Gold Chest", "note": "Dungeon", "href": "/wiki/Gold_Chest", "quantity": "1",
             "rate": {"classic": "1/7 (14.29%)", "expert": "1/7 (14.29%)"}},
            {"entity": "Gold Chest", "note": "Dungeon", "href": "/wiki/Gold_Chest", "quantity": "1",
             "rate": {"master": "1/5 (20%) (Desktop, Console and Mobile versions)"}}]}}))
    found = load_obtained(facts)
    assert [e["source"] for e in found["Lens"]] == ["Demon Eye"]                      # no page box: enemy drops
    assert [e["source"] for e in found["Muramasa"]] == ["Gold Chest (Dungeon)", "Golden Lock Box"]  # the page wins
    assert found["Muramasa"][0]["rate"] == {"classic": "1/7 (14.29%)", "expert": "1/7 (14.29%)", "master": "1/5 (20%)"}
    assert found["Muramasa"][0]["url"].endswith("/wiki/Gold_Chest")



def test_shops_cheapest_first_and_on_any_item(tmp_path):
    import json
    from terraria_rag.trees import _copper, graph, load_shops
    facts = tmp_path / "facts.json"
    row = lambda item, seller, cost: {"item": item, "seller": seller, "cost": cost, "availability": None, "section": None}
    facts.write_text(json.dumps({"shops": [row("Torch", "Merchant", "1 Silver 50 Copper"), row("Torch", "Wizard", "1 Gold"),
                                           row("Torch", "Tax Collector", "3 Defender Medals"), row("Gem", "Merchant", "25 Silver")]}))
    shops = load_shops(facts)
    assert [s["seller"] for s in shops["Torch"]] == ["Merchant", "Wizard", "Tax Collector"]   # medals sort last
    assert _copper("1 Platinum 2 Gold") == 1_020_000
    items = graph("Torch", {**RECIPES}, shops=shops)
    assert items["Torch"]["sold"][0]["url"].endswith("/wiki/Merchant")   # crafted and sold: "Also sold by"
    assert graph("Sword", RECIPES, shops=shops)["Gem"]["sold"][0]["cost"] == "25 Silver"   # not crafted: "Sold by"
