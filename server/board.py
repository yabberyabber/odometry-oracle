"""Finds the AprilTag board in a picture.

The board: 7 x 5 tags of family 36h11, ids 0-34, 40 mm wide, every 50 mm, with double borders and
black squares touching the tag corners.
"""

import math

import cv2
import numpy as np

COLUMNS, ROWS, TAG, PITCH = 7, 5, 40.0, 50.0
FEW = 20  # with fewer tags than this, look again
# The middle of the board, in the coordinates of on_board.
CENTRE = ((TAG - (COLUMNS - 1) * PITCH) / 2, ((ROWS - 1) * PITCH + TAG) / 2)


def on_board(tag, n):
    """Where corner N of a TAG is on the board, in mm."""
    return -(tag % COLUMNS) * PITCH + (0, TAG, TAG, 0)[n], (tag // COLUMNS) * PITCH + (0, 0, TAG, TAG)[n]


def detector():
    options = cv2.aruco.DetectorParameters()
    options.markerBorderBits = 2
    options.minMarkerPerimeterRate = 0.012  # the default ignores tags under 29 pixels in a 4K picture
    return cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11), options)


def detect(gray):
    """The tags in a picture, with rough corners: they may be a square of the pattern off."""
    def look(picture):
        corners, ids, _ = detector().detectMarkers(picture)
        return [(int(i), c[0]) for i, c in zip([] if ids is None else ids.ravel(), corners) if i < COLUMNS * ROWS]

    tags = look(gray)
    if len(tags) < FEW:  # small tags read better enlarged
        larger = look(cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC))
        if len(larger) > len(tags):
            tags = [(i, (c + 0.5) / 2 - 0.5) for i, c in larger]
    return tags


def project(view, points):
    return cv2.perspectiveTransform(np.asarray(points, np.float32).reshape(1, -1, 2), view)[0]


def refine(gray, tags):
    """Exact corners, as (points on the board, pixels), using all tags together. Needs 3 tags."""
    if len(tags) < 3:
        return None
    flat = np.array([on_board(tag, n) for tag, _ in tags for n in range(4)], np.float32)
    rough = np.concatenate([c for _, c in tags]).astype(np.float32)
    view = cv2.findHomography(flat, rough, cv2.LMEDS)[0]
    if view is None:
        return None
    h, w = gray.shape
    for reach in (6, 4):  # mm around each corner to look in; the next edge is 8 mm away
        guess = project(view, flat)
        square = guess.reshape(-1, 4, 2)
        size = np.minimum(np.linalg.norm(square[:, 0] - square[:, 1], axis=1), np.linalg.norm(square[:, 1] - square[:, 2], axis=1)).repeat(4) / TAG
        exact = np.full_like(guess, np.nan)
        for i, (x, y) in enumerate(guess):
            r = int(np.clip(reach * size[i], 2, 40))
            if r + 3 < x < w - r - 3 and r + 3 < y < h - r - 3:
                exact[i] = cv2.cornerSubPix(gray, guess[i].reshape(1, 1, 2).copy(), (r, r), (-1, -1), (3, 60, 0.005))[0, 0]
        good = np.linalg.norm(exact - guess, axis=1) < np.maximum(6 * size, 2)
        if good.sum() < 8:
            return None
        view = cv2.findHomography(flat[good], exact[good], cv2.LMEDS)[0]
        if view is None:
            return None
    miss = np.linalg.norm(project(view, flat) - exact, axis=1)
    good &= miss < max(1.5, 3 * np.median(miss[good]))
    return (flat[good], exact[good]) if good.sum() >= 8 else None


def measure(gray):
    """Where the board is in the picture. The lens isn't calibrated yet, so this is in pixels, with
    the scale at the middle of the board to turn small movements into mm."""
    tags = detect(gray)
    result = {"tags": len(tags), "found": False}
    points = refine(gray, tags)
    if points is None:
        return result
    flat, exact = points
    view = cv2.findHomography(flat, exact, 0)[0]
    if view is None:
        return result
    x, y = CENTRE
    middle, right, down = project(view, [(x, y), (x + 1, y), (x, y + 1)]).astype(float)
    across, along = right - middle, down - middle
    scale = math.sqrt(abs(across[0] * along[1] - across[1] * along[0]))
    miss = np.linalg.norm(project(view, flat) - exact, axis=1)
    return {
        "tags": len(tags), "found": True, "corners": len(flat), "points": points,
        "x": float(middle[0]), "y": float(middle[1]),
        "heading": math.degrees(math.atan2(across[1], across[0])),
        "px_per_mm": scale, "fit_px": float(np.sqrt((miss ** 2).mean())),
        "outline": project(view, [(-300, 0), (40, 0), (40, 240), (-300, 240)]).round(1).tolist(),
    }


def noise(results):
    """The random error of one measurement: 95% are within `mm` and `deg` of the truth. It comes from the
    jumps between one picture and the next, so slow creep doesn't count. None if the board is moving.
    Errors that all pictures share, such as the lens's distortion, can't be seen this way."""
    seen = [r for r in results if r["found"]]
    if len(seen) < 8:
        return None
    xy = np.array([(r["x"], r["y"]) for r in seen]) / np.median([r["px_per_mm"] for r in seen])
    if np.linalg.norm(xy - np.median(xy, axis=0), axis=1).max() > 3:
        return None
    turn = np.unwrap(np.radians([r["heading"] for r in seen]))
    # A difference has twice the variance of one measurement. 2.45 and 1.96 are 95% in two and one dimensions.
    return {"mm": float(2.45 * np.sqrt((np.diff(xy, axis=0) ** 2).mean() / 2)),
            "deg": float(np.degrees(1.96 * np.sqrt((np.diff(turn) ** 2).mean() / 2)))}


def place(result, start=None):
    """Where the middle of the board is, in mm right of and above the middle of the picture, and how far
    it is from START, an earlier result. Rough until the lens is calibrated."""
    if not result["found"]:
        return None
    k = result["px_per_mm"]
    where = {"right": (result["x"] - result["width"] / 2) / k, "up": (result["height"] / 2 - result["y"]) / k, "heading": -result["heading"],
             "view": [result["width"] / k, result["height"] / k]}
    if start and start["found"] and start["width"] == result["width"]:
        where["moved"] = math.hypot(result["x"] - start["x"], result["y"] - start["y"]) / k
        where["turned"] = -((result["heading"] - start["heading"] + 180) % 360 - 180)
    return where


def steadiness(results):
    """How much the measurement wanders over some results of a board that isn't moving."""
    seen = [r for r in results if r["found"]]
    if len(seen) < 5:
        return None
    xy = np.array([(r["x"], r["y"]) for r in seen]) / np.median([r["px_per_mm"] for r in seen])
    turn = np.unwrap(np.radians([r["heading"] for r in seen]))
    spread = np.linalg.norm(xy - xy.mean(0), axis=1)
    half = len(seen) // 2
    return {
        "frames": len(seen),
        "spread_mm": float(np.sqrt((spread ** 2).mean())), "worst_mm": float(spread.max()),
        "drift_mm": float(np.linalg.norm(xy[half:].mean(0) - xy[:half].mean(0))),
        "heading_deg": float(np.degrees(turn.std())),
    }
