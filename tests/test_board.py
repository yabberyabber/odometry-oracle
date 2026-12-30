"""Draws the board at a known place in a 4K picture and checks that it's found there."""

import math
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "server"))
import board

DOT = 10  # pixels per mm in the drawing
EDGE = 20  # white mm around the board


def drawing():
    w, h = 340 + 2 * EDGE, 240 + 2 * EDGE
    art = np.full((h * DOT, w * DOT), 255, np.uint8)
    words = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    for tag in range(35):
        x, y = board.on_board(tag, 0)
        x, y = int(x + 300 + EDGE) * DOT, int(y + EDGE) * DOT
        art[y:y + 400, x:x + 400] = cv2.aruco.generateImageMarker(words, tag, 400, borderBits=2)
        for dx, dy in ((-100, -100), (400, -100), (-100, 400), (400, 400)):
            art[y + dy:y + dy + 100, x + dx:x + dx + 100] = 0
    return art


ART = drawing()


def picture(x, y, heading, scale=1.1, noise=3, seed=0):
    """The board's middle at pixel X, Y, seen from straight above."""
    c, s = scale * math.cos(math.radians(heading)), scale * math.sin(math.radians(heading))
    mx, my = board.CENTRE
    place = np.array([[c, -s, x - c * mx + s * my], [s, c, y - s * mx - c * my], [0, 0, 1]])
    # Pixel centres: drawing pixel i covers i/DOT to (i+1)/DOT mm.
    to_mm = np.array([[1 / DOT, 0, 0.5 / DOT - 300 - EDGE], [0, 1 / DOT, 0.5 / DOT - EDGE], [0, 0, 1]])
    soft = cv2.GaussianBlur(ART, (0, 0), 0.5 * DOT / scale)
    flat = cv2.warpPerspective(soft, place @ to_mm, (3840, 2160), flags=cv2.INTER_LINEAR, borderValue=140)
    grain = np.random.default_rng(seed).normal(0, noise, flat.shape)
    return np.clip(flat + grain, 0, 255).astype(np.uint8)


@pytest.mark.parametrize("x,y,heading", [(1900.3, 1000.7, 0), (900.2, 700.4, 37), (2800.6, 1500.1, -140)])
def test_finds_board(x, y, heading):
    r = board.measure(picture(x, y, heading))
    assert r["found"] and r["tags"] >= 20
    assert math.hypot(r["x"] - x, r["y"] - y) / r["px_per_mm"] < 0.3
    assert abs((r["heading"] - heading + 180) % 360 - 180) < 0.05
    assert r["px_per_mm"] == pytest.approx(1.1, rel=0.002)


@pytest.mark.parametrize("scale", [0.8, 0.65, 0.5])
def test_small_tags(scale):
    r = board.measure(picture(1900.3, 1000.7, 0, scale))
    assert r["found"] and r["tags"] >= 20
    assert math.hypot(r["x"] - 1900.3, r["y"] - 1000.7) / scale < 0.3


def test_steady():
    s = board.steadiness([board.measure(picture(1900.3, 1000.7, 20, seed=i)) for i in range(6)])
    assert s["frames"] == 6 and s["worst_mm"] < 0.1


def test_noise_ignores_creep():
    rng = np.random.default_rng(1)
    def seen(i, creep):
        return {"found": True, "x": 1000 + creep * i + rng.normal(0, 0.1), "y": 500 + rng.normal(0, 0.1), "heading": 179.99 if i % 2 else -179.99, "px_per_mm": 1.0}
    assert board.noise([seen(i, 0.02) for i in range(30)])["mm"] == pytest.approx(0.245, rel=0.3)
    assert board.noise([seen(i, 1) for i in range(30)]) is None


def test_place():
    a = {"found": True, "x": 1000, "y": 2000, "heading": 170, "px_per_mm": 2.0, "width": 2160, "height": 3840}
    p = board.place({**a, "x": 1060, "y": 1920, "heading": -170}, a)
    assert (p["right"], p["up"]) == (-10, 0) and p["moved"] == 50 and p["turned"] == -20


def test_nothing_there():
    r = board.measure(np.full((2160, 3840), 128, np.uint8))
    assert r == {"tags": 0, "found": False}
    assert board.steadiness([r] * 10) is None
