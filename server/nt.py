"""Reads the robot's pose over NetworkTables 4. It only ever subscribes: nothing is written to the robot."""

import asyncio
import io
import json
import logging
import math
import random
import re
import struct
import time
from collections import deque

import aiohttp
import msgpack

log = logging.getLogger("oracle.nt")
PORT = 5810
PROTOCOLS = ("v4.1.networktables.first.wpi.edu", "networktables.first.wpi.edu")


def address(text):
    """(host, port) from what someone typed: a team number, a name or an IP address, maybe with a port."""
    text = text.strip()
    if re.fullmatch(r"\d{1,5}", text):
        return f"10.{int(text) // 100}.{int(text) % 100}.2", PORT
    match = re.fullmatch(r"([A-Za-z0-9.-]+)(?::(\d{1,5}))?", text)
    if not match or not 0 < int(match[2] or PORT) < 65536:
        raise ValueError("Give a team number, a name or an IP address, such as 973 or 10.9.73.2.")
    return match[1], int(match[2] or PORT)


def pose2d(data):
    x, y, heading = struct.unpack("<3d", data)
    return x, y, heading


def pose3d(data):
    x, y, _, w, i, j, k = struct.unpack("<7d", data)
    return x, y, math.atan2(2 * (w * k + i * j), 1 - 2 * (j * j + k * k))


POSES = {"struct:Pose2d": pose2d, "struct:Pose3d": pose3d}


def likely(name):
    """How much a topic's name sounds like the pose from wheels and gyro alone."""
    name = name.lower()
    score = 10 * ("odometryonly" in name) + 5 * ("odom" in name) + 2 * ("estimat" in name) + name.endswith("pose")
    return score - 8 * bool(re.search(r"truth|target|goal|desired|setpoint|vision|limelight|/ll|llonly|fused|tag|component", name))


class Robot:
    """Stays connected to one robot, and calls on_pose(sample) for each value of the chosen topic. A sample is
    a dict with t (our clock, seconds), robot_time (theirs), x and y (metres) and heading (radians)."""

    def __init__(self, on_pose):
        self.on_pose = on_pose
        self.address, self.topic, self.chosen = None, None, False
        self.topics, self.by_id = {}, {}  # pose topics by name; all by id
        self.connected, self.error = False, None
        self.recent, self.latest = deque(maxlen=400), None
        self.pings, self.socket, self.task = deque(maxlen=30), None, None

    def aim(self, text):
        """Connect to another robot, or none if TEXT is empty."""
        target = address(text) if text else None
        if self.task:
            self.task.cancel()
        self.address, self.error = text or None, None
        self.lost()
        self.task = asyncio.ensure_future(self.stay(*target)) if target else None

    def lost(self):
        self.connected, self.socket, self.latest = False, None, None
        self.topics, self.by_id = {}, {}
        self.pings.clear()
        self.recent.clear()

    async def choose(self, name):
        self.topic, self.chosen, self.latest = name or None, bool(name), None
        self.recent.clear()
        if not name:
            self.guess()
        await self.listen()

    def guess(self):
        best = max(self.topics, key=likely, default=None)
        if not self.chosen:
            self.topic = best if best and likely(best) >= 5 else None

    async def listen(self):
        # Not before the clocks are compared: the value sent first may be the only one while the robot stands still.
        if self.socket and self.topic and self.pings:
            await self.socket.send_str(json.dumps([
                {"method": "unsubscribe", "params": {"subuid": 2}},
                {"method": "subscribe", "params": {"topics": [self.topic], "subuid": 2, "options": {"all": True, "periodic": 0.01}}}]))

    async def stay(self, host, port):
        while True:
            try:
                await self.visit(host, port)
                self.error = "The robot closed the connection."
            except (aiohttp.ClientError, OSError, asyncio.TimeoutError, ValueError) as e:
                log.info("%s:%s: %r", host, port, e)
                self.error = f"Can't reach NetworkTables at {host}:{port}. Is the robot on, and is this computer on its network?"
            self.lost()
            await asyncio.sleep(2)

    async def visit(self, host, port):
        async with aiohttp.ClientSession() as web, web.ws_connect(
                f"ws://{host}:{port}/nt/odometry-oracle-{random.randrange(10**6)}", protocols=PROTOCOLS, max_msg_size=2**24,
                timeout=aiohttp.ClientWSTimeout(ws_close=1), heartbeat=5) as socket:
            self.socket = socket
            await socket.send_str(json.dumps([{"method": "subscribe", "params": {"topics": [""], "subuid": 1, "options": {"prefix": True, "topicsonly": True}}}]))
            pinging = asyncio.ensure_future(self.ping(socket))
            try:
                async for message in socket:
                    if message.type == aiohttp.WSMsgType.TEXT:
                        await self.told(json.loads(message.data))
                    elif message.type == aiohttp.WSMsgType.BINARY:
                        self.received(message.data)
            finally:
                pinging.cancel()

    async def ping(self, socket):
        for i in range(10**9):
            await socket.send_bytes(msgpack.packb([-1, 0, 2, time.time_ns() // 1000]))
            await asyncio.sleep(0.1 if i < 5 else 2)

    async def told(self, messages):
        fresh = False
        for m in messages:
            about = m.get("params", {})
            if m.get("method") == "announce":
                self.by_id[about["id"]] = about["name"], about["type"]
                if about["type"] in POSES:
                    self.topics[about["name"]] = about["type"]
                    fresh = True
            elif m.get("method") == "unannounce":
                name, _ = self.by_id.pop(about["id"], (None, None))
                self.topics.pop(name, None)
        if fresh or (self.topic and not self.connected):
            before = self.topic
            self.guess()
            if self.topic != before or not self.connected:
                self.latest = None
                self.recent.clear()
                await self.listen()
        self.connected, self.error = True, None

    def received(self, data):
        now = time.time_ns() // 1000
        for number, stamp, _, value in msgpack.Unpacker(io.BytesIO(data)):
            if number == -1:
                self.pings.append(((now - value) / 2, stamp - (now + value) / 2))
                if len(self.pings) == 1:
                    asyncio.ensure_future(self.listen())
                continue
            name, kind = self.by_id.get(number, (None, None))
            if name != self.topic or kind not in POSES or not self.pings:
                continue
            try:
                x, y, heading = POSES[kind](value)
            except (struct.error, TypeError):
                continue
            if not all(map(math.isfinite, (x, y, heading))):
                continue
            ahead = min(self.pings)[1]
            self.latest = {"t": (stamp - ahead) / 1e6, "robot_time": stamp / 1e6, "x": x, "y": y, "heading": heading}
            self.recent.append(self.latest)
            self.on_pose(self.latest)

    def describe(self):
        now = time.time()
        times = [s["t"] for s in self.recent if s["t"] > now - 5]
        return {"address": self.address, "connected": self.connected, "error": self.error, "topic": self.topic,
                "topic_chosen_by": "person" if self.chosen else "guess", "topic_exists": self.topic in self.topics,
                "topics": [{"name": n, "type": self.topics[n].removeprefix("struct:")} for n in sorted(self.topics, key=lambda n: (-likely(n), n))],
                "pose": self.latest and {"x_m": self.latest["x"], "y_m": self.latest["y"], "heading_deg": math.degrees(self.latest["heading"]), "age_s": now - self.latest["t"]},
                # NetworkTables doesn't repeat a value that hasn't changed, so this drops when the robot is still.
                "values_per_s": len(times) / 5, "clock_margin_ms": min(self.pings)[0] / 1000 if self.pings else None}
