"""Compares where a robot really went with where it thinks it went. A phone on the ceiling sends pictures
of a board on the robot, and the robot's odometry comes over NetworkTables."""

import asyncio
import base64
import io
import json
import logging
import os
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import segno
from aiohttp import web

import board
import link
import mcp
import nt
import runs

DATA = Path(os.environ.get("DATA", "/data"))
PORT = int(os.environ.get("PORT", "8080"))
LINK_PORT = int(os.environ.get("LINK_PORT", "8460"))
# Where the phone finds us, and the page it opens: it needs https for the camera.
ADDRESS = os.environ.get("ADDRESS", "127.0.0.1")
PAGE = os.environ.get("PAGE", "https://yabberyabber.github.io/odometry-oracle/")
HOSTS = [h for h in os.environ.get("HOSTS", "").split(",") if h]  # other names this page may be opened by
WEB = Path(__file__).parent / "web"
WINDOW = 30  # frames that steadiness is judged over

log = logging.getLogger("oracle")
pool = ThreadPoolExecutor(1)
state = {"jpeg": None, "status": None, "small": (None, None)}
arrivals = deque(maxlen=100)
recent = deque(maxlen=WINDOW)
recorder, store = runs.Recorder(DATA / "runs"), runs.Store(DATA / "runs", DATA / "lens.json")
robot = nt.Robot(recorder.odometry)
sums = ThreadPoolExecutor(1)  # comparing runs, away from the pictures
progress = {"at": 0, "job": None, "result": None}  # the comparison of the run that's going on
session = {"started": None, "ended": None, "results": [], "turned": False}  # what's between Start and Stop measuring


def write_log(entry):
    with open(DATA / "frames.jsonl", "a") as f:
        f.write(json.dumps({"time": round(time.time(), 3), **entry}) + "\n")


def work(jpeg):
    start = time.perf_counter()
    gray = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        return None
    decoded = time.perf_counter()
    result = board.measure(gray)
    done = time.perf_counter()
    return {**result, "width": gray.shape[1], "height": gray.shape[0], "bytes": len(jpeg),
            "decode_ms": round((decoded - start) * 1000), "measure_ms": round((done - decoded) * 1000)}


def number(value):
    return float(value) if isinstance(value, (int, float)) and abs(value) < 1e12 else None


def delays(header, done):
    """Where the time went, in ms. The phone gives the time the picture was taken by our clock."""
    taken, encode = number(header.get("taken")), number(header.get("encode"))
    if taken is None or encode is None:
        return None
    received = header["received"]
    return {"total": (done - taken) * 1000, "encode": encode, "send": (received - taken) * 1000 - encode, "measure": (done - received) * 1000,
            "margin": number(header.get("margin")), "from_camera": bool(header.get("from_camera"))}


def smaller():
    """The latest picture at half size, for the laptop's page: full ones would crowd the Wi-Fi."""
    jpeg, (made_from, small) = state["jpeg"], state["small"]
    if made_from is not jpeg:
        image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_REDUCED_COLOR_2)
        small = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
        state["small"] = jpeg, small
    return small


def rate():
    now = time.time()
    seen = [t for t in arrivals if t > now - 10]
    return (len(seen) - 1) / (seen[-1] - seen[0]) if len(seen) > 1 else 0


async def on_frame(phone, header, jpeg):
    result = await asyncio.get_running_loop().run_in_executor(pool, work, jpeg)
    if result is None:
        return phone.say("result", id=header.get("id"), error="not a picture")
    points = result.pop("points", None)
    if recent and (recent[-1]["width"], recent[-1]["height"]) != (result["width"], result["height"]):
        recent.clear()
    recent.append(result)
    measuring = session["started"] and not session["ended"]
    if measuring:
        if session["results"] and session["results"][0]["width"] != result["width"]:
            session["turned"] = True  # pixels before and after can't be compared
        session["results"].append(result)
    status = {**result, "steady": board.steadiness(recent), "noise": board.noise(recent), "received": time.time()}
    status["delay"] = delays(header, status["received"])
    if measuring:
        taken, late = number(header.get("taken")), number(header.get("margin"))
        # A phone page from before the clocks were compared doesn't say when; then the time it arrived has to do.
        recorder.camera(taken or header["received"], late if taken else None, result, points)
    first = next((r for r in session["results"] if r["found"]), None)
    status["place"] = board.place(result, first)
    arrivals.append(status["received"])
    state.update(jpeg=jpeg, status=status)
    write_log({"kind": "frame", "measuring": bool(measuring), "delay": status["delay"], **{k: v for k, v in result.items() if k != "outline"}})
    phone.say("result", id=header.get("id"), **status)


async def on_message(phone, message):
    if message["type"] == "note":  # about the camera, and errors that would otherwise be seen only there
        text = json.dumps(message.get("data"))[:20000]
        log.info("phone: %s", text)
        write_log({"kind": "phone", "data": text})
    elif message["type"] == "state":
        phone.state = {k: v for k, v in message.items() if k != "type"}
    elif message["type"] == "reset":
        recent.clear()
    elif message["type"] == "save":
        phone.say("saved", name=save_picture())


def phones_now():
    return state.get("phones") and state["phones"].current


def in_view():
    last = state["status"]
    return bool(last and last["found"] and time.time() - last["received"] < 5)


def measuring(on, note=""):
    if on:
        robot_now = robot.describe()
        recorder.start(note, {"robot": robot_now["address"], "topic": robot_now["topic"], "clock_margin_ms": robot_now["clock_margin_ms"]})
        if robot.latest:  # it isn't sent again while the robot stands still
            recorder.odometry({**robot.latest, "t": min(robot.latest["t"], time.time())})
        progress.update(at=0, result=None)
        recent.clear()
        session.update(started=time.time(), ended=None, results=[], turned=False)
    elif session["started"] and not session["ended"]:
        session["ended"] = time.time()
        recorder.stop()
    else:
        return
    write_log({"kind": "measuring", "on": on, **({} if on else {"summary": summary()})})


def summary():
    if not session["started"]:
        return None
    results = session["results"]
    return {"on": not session["ended"], "seconds": (session["ended"] or time.time()) - session["started"], "pictures": len(results),
            "found": sum(r["found"] for r in results), "turned": session["turned"],
            "steady": None if session["turned"] else board.steadiness(results)}


async def compare(name):
    return await asyncio.get_running_loop().run_in_executor(sums, store.compare, name)


async def compare_all(names):
    results = [await compare(n) for n in names]
    return {"together": runs.together(results), "runs": results}


def so_far():
    """The comparison of the run that's going on, at most 3 s old, or None."""
    if not recorder.on:
        return None
    if progress["job"] and progress["job"].done():
        job, progress["job"] = progress["job"], None
        if not job.exception() and job.result()["run"] == recorder.about["id"]:
            progress["result"] = job.result()
    if not progress["job"] and time.time() - progress["at"] > 3:
        progress.update(at=time.time(), job=asyncio.ensure_future(compare(recorder.about["id"])))
    return progress["result"]


def follow(address, topic):
    """Remember the robot and topic, for the next start."""
    (DATA / "settings.json").write_text(json.dumps({"address": address, "topic": topic}))


async def set_robot(address=None, topic=None):
    if recorder.on:
        raise ValueError("Stop measuring first.")
    if address is not None and address != (robot.address or ""):
        robot.aim(address)
        if topic is None and robot.chosen:
            topic = ""  # another robot may name it differently
    if topic is not None:
        if topic and robot.connected and topic not in robot.topics:
            raise ValueError("The robot has no pose topic with that name.")
        await robot.choose(topic)
    follow(robot.address, robot.topic if robot.chosen else None)


def save_picture():
    if state["jpeg"] is None:
        return None
    folder = DATA / "saved"
    folder.mkdir(exist_ok=True)
    name = time.strftime("%Y%m%d-%H%M%S") + f"-{time.time_ns() // 1000000 % 1000:03}.jpg"
    (folder / name).write_bytes(state["jpeg"])
    return name


@web.middleware
async def guard(request, handler):
    """Keeps other websites from using or reading this page through a browser on this network."""
    name = request.url.host or ""
    if not (name in ("localhost", *HOSTS) or name.replace(".", "").isdigit() or name.endswith(".local")):
        raise web.HTTPForbidden(text="open this by address")
    if request.method == "POST" and request.headers.get("Origin") not in (None, f"http://{request.host}"):
        raise web.HTTPForbidden(text="wrong origin")
    return await handler(request)


def app(phones, url):
    qr = io.BytesIO()
    segno.make(url, error="m", micro=False).save(qr, kind="svg", scale=6, border=4, light="#fff")
    fresh = {"Cache-Control": "no-store"}

    def page(name):
        async def serve(request):
            return web.FileResponse(WEB / name, headers={"Cache-Control": "no-cache"})
        return serve

    async def latest(request):
        if state["jpeg"] is None:
            raise web.HTTPNotFound(text="no picture yet")
        return web.Response(body=state["jpeg"], content_type="image/jpeg", headers=fresh)

    async def small(request):
        if state["jpeg"] is None:
            raise web.HTTPNotFound(text="no picture yet")
        return web.Response(body=await asyncio.to_thread(smaller), content_type="image/jpeg", headers=fresh)

    async def status(request):
        return web.json_response({"connected": phones.current is not None, "phone": phones.current and phones.current.state, "link": url, "session": summary(), "rate": rate(), "robot": robot.describe(), "run": recorder.about if recorder.on else None, "so_far": so_far(), "lens": runs.geometry.load_lens(DATA / "lens.json") is not None, "last": state["status"]}, headers=fresh)

    async def code(request):
        return web.Response(body=qr.getvalue(), content_type="image/svg+xml", headers=fresh)

    async def order(request):
        """A button on the laptop's page."""
        wish = await request.json()
        what = wish.get("do")
        if what == "save":
            return web.json_response({"name": save_picture()})
        if what in ("measure", "finish"):
            measuring(what == "measure", str(wish.get("note") or "")[:200])
        elif what == "robot":
            try:
                await set_robot(wish.get("address"), wish.get("topic"))
            except ValueError as e:
                raise web.HTTPBadRequest(text=str(e))
        elif what not in ("start", "stop", "test"):
            raise web.HTTPBadRequest(text="unknown")
        elif phones.current is None:
            raise web.HTTPConflict(text="The phone isn't connected.")
        else:
            phones.current.say("do", what=what, camera=wish.get("camera"))
        return web.json_response({})

    async def listing(request):
        names = [n for n in store.names() if not (recorder.on and n == recorder.about["id"])][:30]
        return web.json_response(await compare_all(names), headers=fresh)

    async def download(request):
        name, kind = request.match_info["name"], request.match_info["kind"]
        try:
            path = store.path(name)
            if kind == "samples.jsonl":
                body = (path / kind).read_bytes()
            elif kind == "comparison.json":
                body = json.dumps(await compare(name), indent=1).encode()
            else:
                result = await compare(name)
                tracks = store.own(name).get("tracks")
                if not tracks:
                    raise web.HTTPConflict(text="This run has no usable camera and odometry data: " + " ".join(result["problems"]))
                body = await asyncio.get_running_loop().run_in_executor(sums, runs.wpilog, tracks, result["board_offset"], store.about(name))
        except KeyError:
            raise web.HTTPNotFound(text="no such run")
        return web.Response(body=body, content_type="application/octet-stream", headers={"Content-Disposition": f'attachment; filename="{name}-{kind}"'})

    a = web.Application(middlewares=[guard])
    a.router.add_post("/mcp", tools.server.handle)
    a.router.add_get("/runs", listing)
    a.router.add_get("/runs/{name}/{kind:samples\\.jsonl|comparison\\.json|run\\.wpilog}", download)
    a.add_routes([web.get("/", page("view.html")), web.get("/camera", page("camera.html")),
                  web.get("/latest.jpg", latest), web.get("/small.jpg", small), web.get("/status", status), web.get("/qr.svg", code), web.post("/do", order)])
    return a


async def serve():
    DATA.mkdir(parents=True, exist_ok=True)
    if (DATA / "settings.json").exists():
        saved = json.loads((DATA / "settings.json").read_text())
        await robot.choose(saved.get("topic"))
        robot.aim(saved.get("address"))
    certificate, password = link.identity(DATA / "link.json")
    key = base64.urlsafe_b64encode(bytes.fromhex(link.fingerprint(certificate))).decode().rstrip("=")
    url = f"{PAGE}#v=1&a={ADDRESS}:{LINK_PORT}&p={password}&k={key}"
    _, phones = await asyncio.get_running_loop().create_datagram_endpoint(
        lambda: link.Link(certificate, password, on_frame, on_message), local_addr=("0.0.0.0", LINK_PORT))
    state["phones"] = phones
    runner = web.AppRunner(app(phones, url), access_log=None)
    await runner.setup()
    await web.TCPSite(runner, port=PORT).start()
    log.info("ready: page on %s, phones on UDP %s:%s", PORT, ADDRESS, LINK_PORT)
    await asyncio.Event().wait()


import tools  # noqa: E402  it uses what's above

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    asyncio.run(serve())
