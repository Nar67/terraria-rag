from trees import as_text, build, crafting_recipes, raw_materials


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
    from trees import graph
    recipes = {**RECIPES, "Gem": [recipe("Gem", [("Dust", 5)], "Furnace"), recipe("Gem", [("Shard", 2)], "Anvil")]}
    g = graph("Sword", recipes)
    assert [r["ingredients"] for r in g["Gem"]["recipes"]] == [[["Dust", 5]], [["Shard", 2]]]
    assert "Dust" in g and "Shard" in g and g["Ore"]["recipes"] == []
    assert "Bar" in graph("Sword", recipes, depth=1) and graph("Sword", recipes, depth=1)["Bar"]["recipes"] == []


def test_page_embeds_the_data_safely():
    import json
    import re
    from trees import as_html
    page = as_html("Sword", {**RECIPES, "Sword": [recipe("Sword", [("</script><b>x", 1)], "Anvil")]})
    blob = re.search(r"<script type='application/json' id='data'>(.*?)</script>", page, re.S)[1]
    assert json.loads(blob)["root"] == "Sword" and "</script><b>" not in blob


def test_item_finder_whole_words_longest_known_name_first():
    from trees import ItemFinder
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
    from trees import item_id_names
    text = "Item IDs > ID list\nID | Name | Internal name\n463 | Chest Statue | ChestStatue\n6171 | Bejeweled Staff (unobtainable) | B\n"
    assert item_id_names([text]) == {"Chest Statue", "Bejeweled Staff"}


def test_icons_point_at_saved_sprites_only(tmp_path, monkeypatch):
    import trees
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
    import sprites
    monkeypatch.setattr(sprites, "SPRITES_DIR", tmp_path)
    urls = {"Sword": "https://w/images/Sword.png", "Bar": "https://w/images/Bar.png",
            "Ore": "https://w/images/Ore.png", "Gem": "https://w/images/Gem.png", "Gel": None}
    monkeypatch.setattr(sprites, "wiki_icon_url", urls.get)
    monkeypatch.setattr(sprites, "sprite_file", lambda i: urls[i] and urls[i].rsplit("/", 1)[1])
    (tmp_path / "Bar.png").write_bytes(b"png")
    assert sprites.wanted_items({"Sword": RECIPES["Sword"], "Bar": [recipe("Bar", [("Ore", 3)])]}) == \
        ["Bar", "Gem", "Ore", "Sword"]
    assert sprites.todo(["Sword", "Bar", "Ore", "Gem", "Gel"], {"Gem.png"}) == [
        ("Ore.png", "https://w/images/Ore.png"), ("Sword.png", "https://w/images/Sword.png")]
