"""Runs: what the camera and the robot each said between Start and Stop measuring, and how they differ.

A run is a folder with run.json (about it) and samples.jsonl (one line per camera picture or odometry
value, both timed by this computer's clock). Camera lines keep the corners of the tags in pixels, so that
a run can be worked out again with a better lens calibration.
"""

import bisect
import cmath
import json
import logging
import math
import re
import struct
import time

import numpy as np

import board
import geometry

log = logging.getLogger("oracle.runs")
STILL_MM, STILL_DEG = 4, 0.3  # further than this from where it began, and the robot has set off
SPIN = math.radians(60)  # with less turning than this, the board's place on the robot can't be worked out


class Recorder:
    def __init__(self, folder):
        self.folder, self.about, self.file = folder, None, None

    @property
    def on(self):
        return self.file is not None

    def start(self, note, about):
        self.stop()
        now = time.time()
        name = time.strftime("%Y%m%d-%H%M%S", time.gmtime(now))
        while (self.folder / name).exists():
            name += "b"
        (self.folder / name).mkdir(parents=True)
        self.about = {"id": name, "note": note or "", "started": now, "ended": None, "pictures": 0, "pictures_with_board": 0, "odometry_values": 0, **about}
        self.file = open(self.folder / name / "samples.jsonl", "w")
        self.save()
        return name

    def save(self):
        path = self.folder / self.about["id"] / "run.json"
        path.with_suffix(".new").write_text(json.dumps(self.about, indent=1))
        path.with_suffix(".new").replace(path)

    def write(self, entry):
        if self.file:
            self.file.write(json.dumps(entry) + "\n")
            self.file.flush()

    def camera(self, t, margin_ms, result, points):
        if not self.file:
            return
        self.about["pictures"] += 1
        self.about["size"] = [result["width"], result["height"]]
        entry = {"from": "camera", "t": t, "margin_ms": margin_ms, "tags": result["tags"], "size": self.about["size"], "found": points is not None}
        if points is not None:
            self.about["pictures_with_board"] += 1
            entry["corners"] = np.c_[points[0], np.round(points[1], 3)].tolist()
        self.write(entry)

    def odometry(self, sample):
        if self.file:
            self.about["odometry_values"] += 1
            self.write({"from": "robot", **sample})

    def stop(self):
        if not self.file:
            return None
        self.file.close()
        self.file = None
        self.about["ended"] = time.time()
        self.save()
        return self.about["id"]


class Store:
    def __init__(self, folder, lens_path):
        self.folder, self.lens_path, self.done = folder, lens_path, {}

    def path(self, name):
        if not re.fullmatch(r"[0-9]{8}-[0-9]{6}b*", str(name)) or not (self.folder / name / "run.json").exists():
            raise KeyError(f"There is no run {name!r}.")
        return self.folder / name

    def about(self, name):
        return json.loads((self.path(name) / "run.json").read_text())

    def names(self):
        return sorted((p.parent.name for p in self.folder.glob("*/run.json")), reverse=True) if self.folder.exists() else []

    def samples(self, name):
        with open(self.path(name) / "samples.jsonl") as f:
            return [json.loads(line) for line in f if line.endswith("\n")]

    def offset(self, name):
        """The board's place on the robot, from the nearest run (at or before this one if any) that shows it."""
        others = self.names()
        for other in [n for n in others if n < name] + [n for n in reversed(others) if n > name]:
            found = self.own(other).get("board_offset")
            if found:
                return {**found, "from_run": other}
        return None

    def own(self, name):
        """What a run shows by itself, kept until the lens changes. A run still going isn't kept."""
        lens = self.lens_path.stat().st_mtime if self.lens_path.exists() else None
        about = self.about(name)
        key = name, lens
        if key not in self.done:
            try:
                result = Tracks(self.samples(name), geometry.load_lens(self.lens_path)).own()
            except Exception:
                log.exception("run %s couldn't be worked out", name)
                result = {"problems": ["This run couldn't be worked out. The server's log says why."]}
            if about["ended"] is None:
                return result
            self.done[key] = result
        return self.done[key]

    def compare(self, name):
        about, own = self.about(name), self.own(name)
        tracks = own.get("tracks")
        base = {"run": name, "note": about["note"], "topic": about.get("topic"), "started": about["started"], "ended": about["ended"]}
        if not tracks:
            return {**base, "problems": own["problems"]}
        offset = {**own["board_offset"], "from_run": name} if own.get("board_offset") else self.offset(name)
        key = name, id(own), offset and offset["from_run"]
        if key not in self.done:
            result = {**base, **tracks.compare(offset)}
            if about["ended"] is None:
                return result
            self.done[key] = result
        return self.done[key]


def turn(angles):
    return np.exp(1j * np.asarray(angles))


def solve(columns, wanted):
    return np.linalg.lstsq(np.stack(columns, 1), wanted, rcond=None)[0]


class Tracks:
    """Both paths, as complex numbers (x + iy, in metres) and headings in radians without jumps."""

    def __init__(self, samples, saved_lens):
        self.problems = []
        seen = [s for s in samples if s["from"] == "camera" and s["found"]]
        if seen:
            sizes = [tuple(s["size"]) for s in seen]
            size = max(set(sizes), key=sizes.count)
            if len(set(sizes)) > 1:
                self.problems.append("The picture turned or changed size during the run, so only part of it is used. Lock the phone's rotation.")
                seen = [s for s in seen if tuple(s["size"]) == size]
        self.camera_count = len(seen)
        self.odometry = sorted((s for s in samples if s["from"] == "robot"), key=lambda s: s["t"])
        if len(seen) < 6:
            self.problems.append("The board was seen in fewer than 6 pictures.")
        if not self.odometry:
            self.problems.append("No odometry was recorded. Check the robot's connection and the chosen topic.")
        self.usable = len(seen) >= 6 and bool(self.odometry)
        if not self.usable:
            return
        self.lens = geometry.Lens(size, saved_lens)
        if not self.lens.calibrated:
            self.problems.append("There is no lens calibration for this picture size, so distances may be off by about 3%.")
        pictures = []
        for s in sorted(seen, key=lambda s: s["t"]):
            corners = np.array(s["corners"])
            pictures.append((s["t"], geometry.on_board(corners[:, :2]), self.lens.rays(corners[:, 2:])))
        self.plane = geometry.fit_plane([p[1:] for p in pictures])
        poses = np.array([geometry.lay(a, self.plane.meet(r))[0] for _, a, r in pictures])
        self.t = np.array([p[0] for p in pictures])
        self.camera, self.camera_heading = poses[:, 0] + 1j * poses[:, 1], np.unwrap(poses[:, 2])
        self.times = [s["t"] for s in self.odometry]
        self.robot = np.array([s["x"] + 1j * s["y"] for s in self.odometry])
        self.robot_heading = np.unwrap([s["heading"] for s in self.odometry])
        gaps = np.diff(self.times)
        jumps = np.abs(np.diff(self.robot)) > 0.1 + 8 * np.maximum(gaps, 0)
        if jumps.any():
            self.problems.append("The odometry jumps during the run, as if it was reset. Don't trust the differences.")

    def odometry_at(self, times):
        """Between two values close together, in between. A long gap means that the robot stood still,
        because NetworkTables sends only changes."""
        where, heading = [], []
        for t in times:
            i = bisect.bisect_right(self.times, t) - 1
            if i < 0 or i == len(self.times) - 1:
                i = max(i, 0)
                where.append(self.robot[i])
                heading.append(self.robot_heading[i])
                continue
            a, b = self.times[i], self.times[i + 1]
            a = max(a, b - 0.1) if b - a > 0.3 else a
            part = min(max((t - a) / max(b - a, 1e-9), 0), 1)
            where.append(self.robot[i] + part * (self.robot[i + 1] - self.robot[i]))
            heading.append(self.robot_heading[i] + part * (self.robot_heading[i + 1] - self.robot_heading[i]))
        return np.array(where), np.array(heading)

    def ends(self):
        """How many pictures at the start and at the end show the board at rest."""
        def count(where, heading):
            first, angle = np.median(where[:3].real) + 1j * np.median(where[:3].imag), np.median(heading[:3])
            moved = (np.abs(where - first) > STILL_MM / 1000) | (np.abs(heading - angle) > math.radians(STILL_DEG))
            return int(np.argmax(moved)) if moved.any() else len(where)
        first, last = count(self.camera, self.camera_heading), count(self.camera[::-1], self.camera_heading[::-1])
        if first == len(self.camera):
            return None
        return first, last

    def fit(self, where, heading, offset=None, stretch=False):
        """Lay the odometry over the camera's path: camera = way * odometry + place - turn * offset. OFFSET is from
        the middle of the board to the middle of the robot, seen from the board; fitted if None."""
        ones, spin = np.ones(len(self.t), complex), turn(self.camera_heading)
        columns, wanted = [ones], self.camera + (0 if offset is None else spin * offset)
        travels = np.ptp(where.real) + np.ptp(where.imag) > 0.15
        if travels:
            columns.append(where)
        if offset is None:
            columns.append(-spin)
        found = solve(columns, wanted)
        way = found[1] if travels else 1
        if travels and not stretch:  # turned, but not stretched
            way /= abs(way)
            rest = [c for c in columns if c is not where]
            found = solve(rest, wanted - way * where)
            columns = rest
            left = wanted - way * where - np.stack(rest, 1) @ found
        else:
            left = wanted - np.stack(columns, 1) @ found
        return {"way": way if travels else None, "place": found[0], "offset": found[-1] if offset is None else offset, "left": left}

    def delay(self, offset):
        """How much later than the camera the odometry seems to be, from the shape of the path."""
        def miss(shift):
            f = self.fit(*self.odometry_at(self.t + shift), offset)
            return float((np.abs(f["left"]) ** 2).mean())
        shifts = np.arange(-0.4, 0.401, 0.05)
        costs = [miss(s) for s in shifts]
        i = int(np.argmin(costs))
        if i in (0, len(shifts) - 1) or min(costs[0], costs[-1]) < 1.5 * costs[i] + 1e-7:
            return None
        a, b, c = costs[i - 1:i + 2]
        return float(shifts[i] + 0.05 * (a - c) / (2 * (a - 2 * b + c)))

    def own(self):
        if not self.usable:
            return {"problems": self.problems}
        result = {"problems": self.problems, "tracks": self}
        where, heading = self.odometry_at(self.t)
        if np.ptp(self.camera_heading) > SPIN:
            f = self.fit(where, heading)
            shift = self.delay(None)
            if shift is not None:
                f = self.fit(*self.odometry_at(self.t + shift))
            typical = float(np.sqrt((np.abs(f["left"]) ** 2).mean()))
            if typical < 0.03:
                result["board_offset"] = {"x_m": f["offset"].real, "y_m": f["offset"].imag, "fit_mm": typical * 1000}
        return result

    def compare(self, offset):
        problems = list(self.problems)
        c = complex(offset["x_m"], offset["y_m"]) if offset else 0
        centre = self.camera + turn(self.camera_heading) * c
        ends = self.ends()
        if ends is None:
            problems.append("The robot didn't move.")
            first = last = max(1, len(self.t) // 2)
        else:
            first, last = ends
            for count, name in ((first, "start"), (last, "end")):
                if count < 3:
                    problems.append(f"The robot was still in only {count} pictures at the {name}. Let it stand for 2 or 3 seconds, so that timing doesn't matter.")
            first, last = max(1, first), max(1, last)
        where, heading = self.odometry_at(self.t)

        def change(values):
            return values[-last:].mean() - values[:first].mean()
        moved, turned = change(centre), change(self.camera_heading)
        said, said_turned = change(where), change(heading)

        # The camera's random error, from the pictures at rest.
        rest = np.r_[centre[:first] - centre[:first].mean(), centre[-last:] - centre[-last:].mean()]
        each = math.sqrt((np.abs(rest) ** 2).sum() / 2 / max(first + last - 2, 1))
        chance = 2.45 * each * math.sqrt(1 / first + 1 / last)
        margin = math.hypot(chance, self.lens.error * abs(moved))
        spins = np.r_[self.camera_heading[:first] - self.camera_heading[:first].mean(), self.camera_heading[-last:] - self.camera_heading[-last:].mean()]
        spin_margin = 1.96 * math.sqrt((spins ** 2).sum() / max(first + last - 2, 1)) * math.sqrt(1 / first + 1 / last)
        if not offset and abs(turned) > math.radians(1):
            problems.append("The robot turned, and the board's place on it isn't known yet, so the distance includes the swing of the board. Record a run that spins a full turn or more first.")

        if offset and abs(2 * math.sin(turned / 2)) > 0.1:
            problems.append("The robot turned, so its distance depends on where the board sits on it. That comes from a spin, and is wrong by as much as the robot pivots off its middle, maybe a few cm. Trust the heading; take distances from straight runs.")

        shift = self.delay(c) if ends and offset else None
        f = self.fit(*self.odometry_at(self.t + (shift or 0)), c)
        away = np.abs(f["left"])
        distance, claimed = abs(moved), abs(said)
        far = distance > 0.1
        # The way it went, seen from the robot at the start. The camera sees the board's heading, which differs from
        # the robot's by however the board is mounted: the same in every run, so only changes in it mean anything.
        start = heading[:first].mean()
        ahead = said * cmath.exp(-1j * start)
        seen_way = cmath.phase(moved * cmath.exp(-1j * self.camera_heading[:first].mean())) if far else None
        difference = math.remainder(turned - said_turned, math.tau) if abs(turned - said_turned) < math.pi else turned - said_turned
        return {
            "camera": {"distance_m": distance, "heading_change_deg": math.degrees(turned), "still_pictures": [first, last], "pictures": len(self.t)},
            "odometry": {"distance_m": claimed, "heading_change_deg": math.degrees(said_turned), "forward_m": ahead.real, "left_m": ahead.imag, "values": len(self.times)},
            "delta": {
                "distance_mm": (claimed - distance) * 1000, "distance_percent": 100 * (claimed / distance - 1) if far else None,
                "distance_margin_mm": margin * 1000, "heading_deg": math.degrees(difference), "heading_margin_deg": math.degrees(spin_margin),
                "heading_percent": 100 * (said_turned / turned - 1) if abs(turned) > math.radians(45) else None,
                "beyond_margin": bool(abs(claimed - distance) > margin)},
            "path": {"typical_mm": float(np.sqrt((away ** 2).mean()) * 1000), "worst_mm": float(away.max() * 1000), "odometry_late_ms": shift and shift * 1000},
            "mount_angle_deg": math.degrees(math.remainder(cmath.phase(ahead) - seen_way, math.tau)) if far and claimed > 0.1 else None,
            "board_offset": offset, "lens_calibrated": self.lens.calibrated, "camera_height_above_board_m": self.plane.distance, "problems": problems}

    def aligned(self, offset):
        """The camera's path laid over the odometry's, for showing both on one field."""
        c = complex(offset["x_m"], offset["y_m"]) if offset else 0
        where, heading = self.odometry_at(self.t)
        f = self.fit(where, heading, c)
        way = f["way"] or 1
        centre = (self.camera + turn(self.camera_heading) * c - f["place"]) / way
        lean = cmath.phase(turn(heading - self.camera_heading).mean())
        return self.t, centre, self.camera_heading + lean, np.abs(centre - where)


def together(results):
    """What several runs say between them."""
    straight = [r for r in results if "delta" in r and r["delta"]["distance_percent"] is not None and abs(r["camera"]["heading_change_deg"]) < 15]
    spins = [r for r in results if "delta" in r and r["delta"]["heading_percent"] is not None]
    answer = {"runs": len(results), "straight_runs": len(straight), "spin_runs": len(spins)}

    def share(real, said):
        real, said = np.array(real), np.array(said)
        k = float((real * said).sum() / (real ** 2).sum())
        ratios = said / real
        return {"odometry_per_true": k, "percent": 100 * (k - 1), "spread_percent": float(100 * ratios.std(ddof=1)) if len(ratios) > 1 else None}
    if straight:
        d = share([r["camera"]["distance_m"] for r in straight], [r["odometry"]["distance_m"] for r in straight])
        d["wheel_diameter_factor"] = 1 / d["odometry_per_true"]
        answer["distance"] = d
        angles = [r["mount_angle_deg"] for r in straight if r["mount_angle_deg"] is not None]
        middle = math.degrees(cmath.phase(turn(np.radians(angles)).mean()))
        off = [math.remainder(a - middle, 360) for a in angles]
        answer["direction"] = {"mount_angle_deg": middle, "each_off_by_deg": off}
    # A spin shows the point the robot turned about, which is its middle only if no wheel scrubs more than the others.
    places = [complex(r["board_offset"]["x_m"], r["board_offset"]["y_m"]) for r in results if r.get("board_offset") and r["board_offset"]["from_run"] == r["run"]]
    if len(places) > 1:
        answer["board_offset_disagreement_mm"] = 1000 * max(abs(a - b) for a in places for b in places)
    if spins:
        answer["heading"] = share([r["camera"]["heading_change_deg"] for r in spins], [r["odometry"]["heading_change_deg"] for r in spins])
    return answer


# ---- A copy as a WPILOG, which AdvantageScope opens.
def small(number):
    data = number.to_bytes(8, "little").rstrip(b"\0")
    return data or b"\0"


def record(entry, micros, payload):
    a, b, c = small(entry), small(len(payload)), small(micros)
    return bytes([(len(a) - 1) | (len(b) - 1) << 2 | (len(c) - 1) << 4]) + a + b + c + payload


def wpilog(tracks, offset, about):
    def text(s):
        s = s.encode()
        return struct.pack("<I", len(s)) + s
    out, entries = [b"WPILOG" + struct.pack("<HI", 0x0100, 0)], {}

    def entry(name, kind):
        entries[name] = len(entries) + 1
        out.append(record(0, 0, b"\0" + struct.pack("<I", entries[name]) + text(name) + text(kind) + text("")))
    for name, shape in (("Translation2d", "double x;double y"), ("Rotation2d", "double value"), ("Pose2d", "Translation2d translation;Rotation2d rotation")):
        entry(f"/.schema/struct:{name}", "structschema")
        out.append(record(entries[f"/.schema/struct:{name}"], 0, shape.encode()))
    for name, kind in (("/Oracle/odometry", "struct:Pose2d"), ("/Oracle/camera", "struct:Pose2d"), ("/Oracle/differenceMillimeters", "double"), ("/Oracle/note", "string")):
        entry(name, kind)
    out.append(record(entries["/Oracle/note"], 0, f"{about['id']} {about['note']}".encode()))
    begin = min(tracks.t[0], tracks.times[0])
    lines = [(t, "/Oracle/odometry", struct.pack("<3d", p.real, p.imag, h)) for t, p, h in zip(tracks.times, tracks.robot, tracks.robot_heading)]
    for t, p, h, d in zip(*tracks.aligned(offset)):
        lines += [(t, "/Oracle/camera", struct.pack("<3d", p.real, p.imag, h)), (t, "/Oracle/differenceMillimeters", struct.pack("<d", d * 1000))]
    for t, name, payload in sorted(lines, key=lambda l: l[0]):
        out.append(record(entries[name], int((t - begin) * 1e6), payload))
    return b"".join(out)
