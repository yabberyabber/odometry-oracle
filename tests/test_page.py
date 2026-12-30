from pathlib import Path

HOME = Path(__file__).parents[1]


def test_published_page_is_current():
    assert (HOME / "index.html").read_bytes() == (HOME / "server/web/camera.html").read_bytes()
