import pytest

from terraria_rag.download import file_name, page_url


@pytest.mark.parametrize("title, url", [
    # apostrophes are percent-encoded, as in the sitemap ...
    ("0x33's_Aviators", "https://terraria.wiki.gg/wiki/0x33%27s_Aviators"),
    # ... while ":", "(", ")" and "/" are kept
    ("Guide:Class_setups", "https://terraria.wiki.gg/wiki/Guide:Class_setups"),
    ("Apple_(disambiguation)", "https://terraria.wiki.gg/wiki/Apple_(disambiguation)"),
    ("Recipes/Hardmode_Anvil", "https://terraria.wiki.gg/wiki/Recipes/Hardmode_Anvil"),
])
def test_page_url(title, url):
    assert page_url(title) == url


def test_file_name_has_no_folders():
    assert file_name("Recipes/Hardmode_Anvil") == "Recipes%2FHardmode_Anvil"


def test_import_leaves_sys_path_alone():
    """Importing download must not put its folder on sys.path: a copy of the
    project that links to these files (mutation testing) would otherwise load
    the real modules instead of its own (DEVLOG §88)."""
    import subprocess
    import sys
    from pathlib import Path

    code = "import sys; before = list(sys.path); from terraria_rag import download; print(sys.path == before)"
    out = subprocess.run([sys.executable, "-c", code], cwd=Path(__file__).parent.parent,
                         capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "True"
