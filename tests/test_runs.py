"""Made-up runs with known errors, a made-up robot, and the MCP."""

import asyncio
import cmath
import json
import math
import struct
import sys
import time
from pathlib import Path

import msgpack
import numpy as np
import pytest
from aiohttp import web

sys.path.insert(0, str(Path(__file__).parents[1] / "server"))
import board
import geometry
import mcp
import nt
import runs

LENS = {"size": [2160, 3840], "matrix": [[2744, 0, 1012], [0, 2744, 1928], [0, 0, 1]], "distortion": [0.04, -0.1, 0.005, -0.005, 0], "distance_error": 0.003}
OFFSET, MOUNT = 0.06 - 0.11j, math.radians(25)  # board to robot centre, seen from the board; board heading minus robot heading
FLAT = np.array([board.on_board(tag, n) for tag in range(35) for n in range(4)], float)


def corners(x, y, heading, rng, noise=0.08):
    """The board's corners in the picture of a camera 2.1 m above, tilted by a degree or two."""
    import cv2
    plane = geometry.Plane((0.02, -0.03), 2.1)
    p = geometry.on_board(FLAT) @ np.array([[math.cos(heading), math.sin(heading)], [-math.sin(heading), math.cos(heading)]]) + (x, y)
    space = np.c_[p, np.full(len(p), plane.distance)] @ plane.axes.T * (1, -1, 1)
    px = cv2.projectPoints(space, np.zeros(3), np.zeros(3), np.array(LENS["matrix"], float), np.array(LENS["distortion"]))[0][:, 0]
    return np.c_[FLAT, px + rng.normal(0, noise, px.shape)].tolist()


def drive(folder, path, scale=0.98, gyro=1.0, note="", seed=0, late=0.0):
    """PATH gives the robot's true (x + iy, heading) at a time from 0 to 1. It stands still for 3 s at each end."""
    rng = np.random.default_rng(seed)
    recorder, begin = runs.Recorder(folder), 1000.0
    name = recorder.start(note, {"topic": "/t"})
    way = cmath.exp(1j * 0.7)  # the odometry's frame isn't the camera's
    odometry, before, last = 5 + 2j, path(0)[0], None
    for i in range(1000):  # 100 a second, for 10 s
        t = i / 100
        where, heading = path(min(max((t - 3) / 4, 0), 1))
        odometry += scale * way * (where - before)
        before = where
        value = odometry.real, odometry.imag, math.remainder(gyro * heading + 0.7, math.tau)
        if value != last:  # as NetworkTables does
            recorder.odometry({"t": begin + t + late, "robot_time": t, "x": value[0], "y": value[1], "heading": value[2]})
            last = value
        if i % 40 == 0:
            b = where - cmath.exp(1j * (heading + MOUNT)) * OFFSET
            recorder.camera(begin + t, 1, {"width": 2160, "height": 3840, "tags": 35}, (lambda c: (np.array(c)[:, :2], np.array(c)[:, 2:]))(corners(b.real, b.imag, heading + MOUNT, rng)))
    recorder.stop()
    return name


def ease(s):
    return s * s * (3 - 2 * s)


def store(tmp_path, lens=True):
    if lens:
        (tmp_path / "lens.json").write_text(json.dumps(LENS))
    return runs.Store(tmp_path / "runs", tmp_path / "lens.json")


def straight(angle, length=1.2):
    return lambda s: ((ease(s) - 0.5) * length * cmath.exp(1j * angle), 0.4)


def spin(s):
    return 0.1 + 0.05j, 0.4 + ease(s) * math.tau


def test_finds_wheel_error_and_board(tmp_path, monkeypatch):
    clock = iter(range(1_700_000_000, 1_800_000_000, 60))
    monkeypatch.setattr(runs.time, "time", lambda: next(clock))
    s, folder = store(tmp_path), tmp_path / "runs"
    turned = drive(folder, spin, gyro=1.01)
    ran = [drive(folder, straight(a), seed=i) for i, a in enumerate((0, 1.5, 3))]
    r = s.compare(turned)
    assert r["problems"] == [] and r["board_offset"]["x_m"] == pytest.approx(OFFSET.real, abs=0.001) and r["board_offset"]["y_m"] == pytest.approx(OFFSET.imag, abs=0.001)
    assert r["camera"]["heading_change_deg"] == pytest.approx(360, abs=0.05) and r["delta"]["heading_percent"] == pytest.approx(1, abs=0.02)
    assert r["camera_height_above_board_m"] == pytest.approx(2.1, abs=0.01)
    for name in ran:
        r = s.compare(name)
        assert r["problems"] == [] and r["board_offset"]["from_run"] == turned
        assert r["camera"]["distance_m"] == pytest.approx(1.2, abs=0.001) and r["odometry"]["distance_m"] == pytest.approx(1.176, abs=0.0001)
        assert r["delta"]["distance_mm"] == pytest.approx(-24, abs=1) and r["delta"]["beyond_margin"]
        assert r["mount_angle_deg"] == pytest.approx(25, abs=0.2)
    both = runs.together([s.compare(n) for n in [turned, *ran]])
    assert both["distance"]["percent"] == pytest.approx(-2, abs=0.05) and both["distance"]["wheel_diameter_factor"] == pytest.approx(1 / 0.98, abs=0.0005)
    assert both["heading"]["percent"] == pytest.approx(1, abs=0.02) and both["straight_runs"] == 3


def test_turning_drive_needs_the_board_offset(tmp_path):
    s = store(tmp_path)
    name = drive(tmp_path / "runs", lambda q: ((ease(q) - 0.5) * 1.2, ease(q) * 0.6), scale=1)
    assert any("isn't known yet" in p for p in s.compare(name)["problems"])
    drive(tmp_path / "runs", spin)
    assert any("pivots" in p for p in s.compare(name)["problems"])


def test_late_odometry(tmp_path):
    name = drive(tmp_path / "runs", spin_and_go, scale=1, late=0.12)
    r = store(tmp_path).compare(name)
    assert r["path"]["odometry_late_ms"] == pytest.approx(120, abs=15) and r["path"]["worst_mm"] < 6
    assert abs(r["delta"]["distance_mm"]) < 2


def spin_and_go(s):
    return (ease(s) - 0.5) * 1.0 + 0.2j * math.sin(6 * s), ease(s) * 3


def test_says_what_is_wrong(tmp_path):
    s, folder = store(tmp_path, lens=False), tmp_path / "runs"
    assert any("calibration" in p for p in s.compare(drive(folder, straight(0)))["problems"])
    assert any("didn't move" in p for p in s.compare(drive(folder, lambda q: (0, 0)))["problems"])
    recorder = runs.Recorder(folder)
    name = recorder.start("", {})
    recorder.stop()
    assert len(s.compare(name)["problems"]) == 2
    with pytest.raises(KeyError):
        s.compare("../../etc")


def test_wpilog(tmp_path):
    s = store(tmp_path)
    name = drive(tmp_path / "runs", spin)
    data = runs.wpilog(s.own(name)["tracks"], s.compare(name)["board_offset"], s.about(name))
    assert data[:12] == b"WPILOG\x00\x01\0\0\0\0"
    at, names, count, last = 12, {}, {}, 0
    while at < len(data):  # read it back as the format's description says
        bits = data[at]
        sizes = (bits & 3) + 1, (bits >> 2 & 3) + 1, (bits >> 4 & 7) + 1
        at += 1
        entry, size, stamp = (int.from_bytes(data[at + sum(sizes[:i]):at + sum(sizes[:i + 1])], "little") for i in range(3))
        at += sum(sizes)
        payload = data[at:at + size]
        at += size
        if entry == 0:
            number, length = struct.unpack("<II", payload[1:9])
            names[number] = payload[9:9 + length].decode()
        else:
            count[names[entry]] = count.get(names[entry], 0) + 1
            assert stamp >= last
            last = stamp
            if names[entry] == "/Oracle/odometry":
                assert len(struct.unpack("<3d", payload)) == 3
    assert at == len(data) and count["/Oracle/camera"] == 25 and count["/Oracle/odometry"] > 300


def test_addresses():
    assert nt.address("973") == ("10.9.73.2", 5810) and nt.address(" robot.local:5820 ") == ("robot.local", 5820)
    for bad in ("", "a b", "x:0", "x/y", "1.2.3.4:99999"):
        with pytest.raises(ValueError):
            nt.address(bad)


def test_reads_a_robot():
    """A server that speaks just enough NetworkTables, with a clock 1000 s ahead of ours."""
    asked = []
    names = ["/Telemetry/robot/drive/estimators/fused/pose", "/Telemetry/robot/drive/estimators/odometryOnly/pose", "/Telemetry/robot/robotTruthPose", "/a/pose3", "/speed"]
    kinds = ["struct:Pose2d"] * 3 + ["struct:Pose3d", "double"]

    async def serve(request):
        ws = web.WebSocketResponse(protocols=("networktables.first.wpi.edu",))
        await ws.prepare(request)
        await ws.send_json([{"method": "announce", "params": {"name": n, "id": i, "type": k, "properties": {}}} for i, (n, k) in enumerate(zip(names, kinds))])
        async for m in ws:
            if m.type == web.WSMsgType.BINARY:
                await ws.send_bytes(msgpack.packb([-1, time.time_ns() // 1000 + 10**9, 2, msgpack.unpackb(m.data)[3]]))
            else:
                asked.extend(json.loads(m.data))
                topics = asked[-1]["params"]["topics"]
                if topics[0]:
                    await asyncio.sleep(0.05)
                    half = math.sqrt(0.5)
                    value = struct.pack("<7d", 1, 2, 3, half, 0, 0, half) if topics[0] == "/a/pose3" else struct.pack("<3d", 1, 2, 0.5)
                    await ws.send_bytes(b"".join(msgpack.packb([i, time.time_ns() // 1000 + 10**9, 5, value]) for i in range(4)))
        return ws

    async def go():
        a = web.Application()
        a.router.add_get("/nt/{name}", serve)
        runner = web.AppRunner(a)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        got = []
        robot = nt.Robot(got.append)
        robot.aim(f"127.0.0.1:{site._server.sockets[0].getsockname()[1]}")
        await asyncio.sleep(0.6)
        about = robot.describe()
        await robot.choose("/a/pose3")
        await asyncio.sleep(0.3)
        robot.task.cancel()
        await runner.cleanup()
        return got, about
    got, about = asyncio.run(go())
    assert about["connected"] and about["topic"] == names[1] and len(about["topics"]) == 4 and about["topics"][0]["name"] == names[1]
    assert (got[0]["x"], got[0]["y"], got[0]["heading"]) == (1, 2, 0.5) and abs(got[0]["t"] - time.time()) < 5
    assert got[-1]["heading"] == pytest.approx(math.pi / 2) and len(got) == 2
    assert {a["method"] for a in asked} == {"subscribe", "unsubscribe"}  # it never writes


def test_mcp():
    server = mcp.Server("x", "hello")

    @server.tool(n="a number")
    def double(n: int):
        """Doubles."""
        if n < 0:
            raise ValueError("too small")
        return n * 2

    def ask(method, **params):
        return asyncio.run(server.answer({"jsonrpc": "2.0", "id": 1, "method": method, "params": params}))
    assert ask("initialize", protocolVersion="2025-06-18")["result"]["protocolVersion"] == "2025-06-18"
    assert ask("tools/list")["result"]["tools"][0]["inputSchema"]["required"] == ["n"]
    assert ask("tools/call", name="double", arguments={"n": 4})["result"]["content"][0]["text"] == "8"
    for wrong in ({"n": -1}, {}, {"n": 1, "m": 2}):
        assert ask("tools/call", name="double", arguments=wrong)["result"]["isError"]
    assert "error" in ask("tools/call", name="nope") and "error" in ask("nope")
    assert asyncio.run(server.answer({"jsonrpc": "2.0", "method": "notifications/initialized"})) is None
