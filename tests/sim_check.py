"""The whole tool against the robot simulator: drives it, draws what a ceiling camera would see of a board
on the simulator's true robot, and asks for the results over MCP. See the README for how to start the simulator.

    sim_check.py HOST [EXPECTED_PERCENT]
"""

import asyncio
import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path

import aiohttp
import cv2
import numpy as np

os.environ.update(DATA=tempfile.mkdtemp(), PORT="8481", LINK_PORT="8480")
sys.path[:0] = [str(Path(__file__).parents[1] / "server"), str(Path(__file__).parent)]
import geometry
import main
import nt
from test_board import ART, DOT, EDGE

HOST = sys.argv[1]
TRUTH = "/Telemetry/robot/robotTruthPose"
OFFSET, MOUNT = -0.09 + 0.05j, math.radians(-40)  # board to robot centre as the board sees it; board heading minus robot's
SIZE, PLANE = (2160, 3840), geometry.Plane((0.03, -0.02), 2.2)
LENS = np.array([[2746.0, 0, 1080], [0, 2746, 1920], [0, 0, 1]])
soft = cv2.GaussianBlur(ART, (0, 0), 6)
sticks = [0.0] * 6
enabled = False


def draw(true, middle):
    """A 4K picture of the board from a camera above MIDDLE."""
    heading = true["heading"] + MOUNT
    centre = true["x"] + 1j * true["y"] - middle - np.exp(1j * heading) * OFFSET
    c, s = math.cos(heading), math.sin(heading)
    flat = np.array([[c, -s, centre.real], [s, c, centre.imag], [0, 0, PLANE.distance]])  # board metres to plane
    art = np.array([[1 / DOT, 0, 0.5 / DOT - 300 - EDGE], [0, 1 / DOT, 0.5 / DOT - EDGE], [0, 0, 1]])  # drawing to board mm
    to_m = np.array([[0.001, 0, -0.001 * main.board.CENTRE[0]], [0, -0.001, 0.001 * main.board.CENTRE[1]], [0, 0, 1]])
    view = LENS @ np.diag([1, -1, 1]) @ PLANE.axes @ flat @ to_m @ art
    picture = cv2.warpPerspective(soft, view, SIZE, borderValue=120)
    return cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()


class Phone:
    state = {"mode": "on"}

    def say(self, *_, **__):
        pass


async def driver_station(web):
    async with web.ws_connect(f"ws://{HOST}:3300/wpilibws") as ws:
        while True:
            await ws.send_json({"type": "DriverStation", "device": "", "data": {">enabled": enabled, ">robotMode": 2, ">estop": False, ">fms": False, ">ds": True, ">station": "red1", ">new_data": True}})
            await ws.send_json({"type": "Joystick", "device": "0", "data": {">axes": sticks, ">povs": [0], ">buttons": [False] * 15}})
            await asyncio.sleep(0.02)


async def camera(truth, middle):
    while True:
        true = dict(truth.latest)
        # NetworkTables sends only changes, so a value that's old is still true now.
        taken = max(true["t"], time.time() - 0.03)
        jpeg = await asyncio.to_thread(draw, true, middle)
        await main.on_frame(Phone(), {"id": 1, "received": time.time(), "taken": taken, "encode": 1, "margin": 1}, jpeg)
        await asyncio.sleep(0.05)


async def go():
    global enabled
    async with aiohttp.ClientSession() as web:
        async def ask(tool, **given):
            async with web.post("http://localhost:8481/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": tool, "arguments": given}}) as r:
                result = (await r.json())["result"]
            if result.get("isError"):
                raise SystemExit(f"{tool}: {result['content'][0]['text']}")
            return json.loads(result["content"][0]["text"])

        (main.DATA / "lens.json").write_text(json.dumps({"size": SIZE, "matrix": LENS.tolist(), "distortion": [0] * 5, "distance_error": 0.001}))
        jobs = [asyncio.ensure_future(main.serve()), asyncio.ensure_future(driver_station(web))]
        await asyncio.sleep(1)
        await ask("set_robot", address=HOST)
        truth = nt.Robot(lambda _: None)
        await truth.choose(TRUTH)
        truth.aim(HOST)
        await asyncio.sleep(2)
        print("chosen by itself:", (await ask("list_pose_topics"))["chosen"])
        enabled = True
        await asyncio.sleep(1)
        true = truth.latest
        middle = true["x"] + 1j * true["y"]
        jobs.append(asyncio.ensure_future(camera(truth, middle)))
        await asyncio.sleep(2)
        status = await ask("get_status")
        print("status:", status["camera"]["board_in_view"], status["robot"]["connected"], status["robot"]["values_per_s"], "values a second")

        async def run(note, axis, push, seconds):
            before = dict(truth.latest)
            name = (await ask("start_run", note=note))["run"]
            await asyncio.sleep(1.5)
            sticks[axis] = push
            await asyncio.sleep(seconds)
            sticks[axis] = 0.0
            await asyncio.sleep(2.5)
            r = await ask("stop_run")
            after = truth.latest
            real = math.hypot(after["x"] - before["x"], after["y"] - before["y"])
            d = r["delta"]
            print(f"{note:14} true {real:.4f} m | camera {r['camera']['distance_m']:.4f} m {r['camera']['heading_change_deg']:8.2f} deg | odometry {r['odometry']['distance_m']:.4f} m {r['odometry']['heading_change_deg']:8.2f} deg"
                  f" | delta {d['distance_mm']:.1f} +- {d['distance_margin_mm']:.1f} mm, {d['heading_deg']:.3f} deg | path {r['path']['typical_mm']:.1f} mm | mount {r['mount_angle_deg'] and round(r['mount_angle_deg'], 1)} | {r['problems']}")
            return name, r
        names = []
        for note, axis, push, seconds in PLAN:
            names.append(await run(note, axis, push, seconds))
        print("board offset", [r["board_offset"] for _, r in names[-2:]], "really", OFFSET)
        both = (await ask("compare_runs", runs=[n for n, _ in names]))["together"]
        print(json.dumps(both))
        path = await ask("get_run_path", run=names[0][0], points=5)
        print("path rows", len(path["rows"]))
        async with web.get(f"http://localhost:8481/runs/{names[0][0]}/run.wpilog") as r:
            data = await r.read()
            print("wpilog", r.status, len(data))
            if out := os.environ.get("OUT"):
                Path(out, "sim.wpilog").write_bytes(data)
        enabled = False
        await asyncio.sleep(0.2)
        for j in jobs:
            j.cancel()
        if len(sys.argv) > 2:
            assert abs(both["distance"]["percent"] - float(sys.argv[2])) < 0.2, "the odometry error wasn't found"
            print("found the error")

SPIN_AXIS = int(os.environ.get("SPIN_AXIS", "2"))
PLAN = [("forward", 1, -0.25, 2.6), ("back", 1, 0.25, 2.6), ("left", 0, -0.25, 2.6), ("right", 0, 0.25, 2.6), ("spin", SPIN_AXIS, 0.6, 5), ("spin back", SPIN_AXIS, -0.6, 5)]
if __name__ == "__main__":
    asyncio.run(go())
