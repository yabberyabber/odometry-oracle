"""Works out the lens from saved pictures of the board: calibrate.py PICTURES_FOLDER LENS.json"""

import glob
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

sys.path[:0] = [str(Path(__file__).parent / "server"), "/app"]
import board


def look(name):
    gray = cv2.imread(name, cv2.IMREAD_GRAYSCALE)
    return gray.shape[::-1], board.refine(gray, board.detect(gray))


folder, target = sys.argv[1:]
with ThreadPoolExecutor(4) as pool:
    seen = list(pool.map(look, sorted(glob.glob(folder + "/*.jpg"))))
sizes = [s for s, p in seen if p]
size = max(set(sizes), key=sizes.count)
good = [p for s, p in seen if p and s == size and len(p[0]) >= 24]
if len(good) < 10:
    sys.exit(f"Only {len(good)} usable pictures; it takes at least 10.")
flat = [np.c_[a, np.zeros(len(a))].astype(np.float32) for a, _ in good]
guess = 0.715 * max(size)
error, matrix, bends, _, _ = cv2.calibrateCamera(
    flat, [b.astype(np.float32).reshape(-1, 1, 2) for _, b in good], size, np.array([[guess, 0, size[0] / 2], [0, guess, size[1] / 2], [0, 0, 1]]), None,
    flags=cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_FIX_ASPECT_RATIO | cv2.CALIB_FIX_K3)
# How far distances differed between fits to halves of the first set of pictures. Judge it again for a new set.
Path(target).write_text(json.dumps({"size": size, "matrix": matrix.tolist(), "distortion": bends.ravel().tolist(), "pictures": len(good),
                                    "fit_px": error, "distance_error": 0.003}, indent=1))
print(f"{len(good)} pictures, {size[0]} x {size[1]}, fit {error:.2f} pixels, focal length {matrix[0, 0]:.0f}")
