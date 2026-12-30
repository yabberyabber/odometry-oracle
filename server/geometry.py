"""From pixels to metres on the plane that the board moves in.

The board stays at one height, so all its positions lie in a plane. Fitting that plane to many pictures
at once is much steadier than taking each picture's own distance, and allows for a tilted camera. The
board's size gives the scale.
"""

import json
import math

import cv2
import numpy as np

import board


class Lens:
    """What the camera's lens does, from calibrate.py, or a guess for a phone's main camera."""

    def __init__(self, size, saved=None):
        w, h = size
        self.calibrated = bool(saved) and list(saved["size"]) == [w, h]
        if self.calibrated:
            self.matrix, self.bends = np.array(saved["matrix"]), np.array(saved["distortion"])
            self.error = saved["distance_error"]
        else:
            focal = 0.715 * max(w, h)
            self.matrix, self.bends = np.array([[focal, 0, w / 2], [0, focal, h / 2], [0, 0, 1]]), np.zeros(5)
            self.error = 0.03

    def rays(self, pixels):
        """Directions through PIXELS, as (x, y) at distance 1, with y up: a view from above."""
        flat = cv2.undistortPoints(np.asarray(pixels, np.float64).reshape(-1, 1, 2), self.matrix, self.bends)[:, 0]
        return flat * (1, -1)


def load_lens(path):
    return json.loads(path.read_text()) if path.exists() else None


# The board in metres around its middle, with y up like the rays.
def on_board(points):
    return (np.asarray(points, float) - board.CENTRE) * (0.001, -0.001)


class Plane:
    def __init__(self, tilt=(0.0, 0.0), distance=2.5):
        self.tilt, self.distance = tilt, distance
        a, b = tilt
        x = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
        y = np.array([[math.cos(b), 0, math.sin(b)], [0, 1, 0], [-math.sin(b), 0, math.cos(b)]])
        self.axes = y @ x

    def meet(self, rays):
        """Where the rays meet the plane, in metres, measured in the plane."""
        rays = np.c_[rays, np.ones(len(rays))] @ self.axes
        return rays[:, :2] * (self.distance / rays[:, 2:])


def lay(points, seen):
    """The (x, y, heading) that best puts the board's POINTS where they were SEEN, and what's left over."""
    a, b = points[:, 0] + 1j * points[:, 1], seen[:, 0] + 1j * seen[:, 1]
    ma, mb = a.mean(), b.mean()
    turn = np.vdot(a - ma, b - mb)
    turn /= abs(turn)
    where = mb - turn * ma
    return (where.real, where.imag, math.atan2(turn.imag, turn.real)), b - (where + turn * a)


def fit_plane(pictures, start=None):
    """The plane for PICTURES, a list of (points on the board, rays). Uses at most 40, spread out."""
    pictures = [pictures[i] for i in np.unique(np.linspace(0, len(pictures) - 1, 40).astype(int))]

    def left(p):
        plane = Plane(p[:2], p[2])
        rest = np.concatenate([lay(a, plane.meet(r))[1] for a, r in pictures])
        # Without a spread of positions the tilt is hardly known; then this keeps it near level.
        return np.r_[rest.real, rest.imag, np.array(p[:2]) * 1e-3]

    if start:
        p = np.array([*start.tilt, start.distance])
    else:
        a, r = pictures[0]
        p = np.array([0, 0, np.linalg.norm(np.ptp(a, axis=0)) / np.linalg.norm(np.ptp(r, axis=0))])
    now, damp = left(p), 1e-3
    for _ in range(40):
        slope = np.stack([(left(p + step) - now) / 1e-5 for step in np.eye(3) * 1e-5], 1)
        square = slope.T @ slope
        change = np.linalg.solve(square + damp * np.diag(np.diag(square)), -slope.T @ now)
        after = left(p + change)
        if after @ after < now @ now:
            p, now, damp = p + change, after, damp / 5
            if np.abs(change).max() < 1e-8:
                break
        else:
            damp *= 10
            if damp > 1e6:
                break
    return Plane(tuple(p[:2]), float(p[2]))
