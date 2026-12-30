# Odometry oracle

![A phone on the ceiling looks down at a board of tags on a robot. Its pictures and the robot's odometry both go to the server, which compares them and offers logs, an MCP interface and a web page.](docs/overview.svg)

A robot estimates its position from its wheels and gyro. This **odometry** is always somewhat wrong: a wheel is
slightly smaller than configured, or it slips. The robot can't tell, because it has nothing better to compare with.

Odometry oracle gives it something better. A phone on the ceiling watches a board of tags on the robot
and measures where the robot **really** went. The server also reads where the robot **thinks** it went, and shows the
difference, so that you can tune the odometry and check that it improved.

**In:**

- **Camera localization:** an iPhone sends pictures over the local network. The server finds the board in each and works out
  its position and heading. Nothing needs installing on the phone.
- **Robot odometry:** any `Pose2d` or `Pose3d` that an FRC robot publishes over NetworkTables. It only listens: it never writes
  to the robot or drives it.

**Out:**

- **Detailed logs** of each run, with the camera's and the robot's positions on one clock. They come as JSON lines, and as a
  WPILOG file for AdvantageScope.
- **An MCP interface,** so that an agent can start and stop runs, read the differences and suggest what to change.
- **A web page** with the live picture, the controls, and a table of how far the odometry was off in each run.

**How far along it is:** tested against a robot simulator with drawn pictures, where it found a 2% wheel size error to within
0.03%. It hasn't been used with a real robot yet.

The board has 7 x 5 AprilTags (36h11, ids 0-34), 40 mm wide and 50 mm apart, with double borders and black 10 mm squares at
their corners. It looks like a ChArUco board, but is read as separate AprilTags. For another board, change `server/board.py`.

## Why not just use Limelights mounted on the robot?

Use them too: they do a different job. A Limelight tells the robot where it is anywhere on the field, live, while it's
moving. That's what you want in a match. Odometry oracle covers a few square metres and works best with a robot that stops
at each end. In exchange, it's a better ruler for tuning:

- **Easier geometry.** A camera looking straight down sees the robot's movement as movement across the picture, which
  cameras measure well. A camera on the robot has to judge its distance to a tag, which they measure less well, and
  increasingly so with distance.
- **Heading errors don't grow into position errors.** To a camera on the robot, being wrong by 0.5° about a tag 3 m away
  looks like 26 mm of movement.
- **Less to get right first.** A Limelight's field position also depends on where it's mounted on the robot and where every
  tag is on the field. Here, neither matters for a straight run.
- **Independent of the robot.** Some Limelight modes, such as MegaTag2, take the heading from the robot's own gyro, so
  they can't be used to check that gyro.

Better odometry also helps your Limelights, because the robot relies on it between sightings and when no tags are in view.
You can even pick a vision-based pose as the topic and measure that against the ceiling camera.

**When you don't need this:** to tune only the wheel diameter, a long straight drive and a tape measure work well. The
oracle adds heading, the whole path and quick repeats.

We haven't yet compared the two side by side.

## Start it

    ./run.sh    # build, start, and print the address to open

It needs Docker. Open the address on the computer and scan the QR code with the iPhone's camera app. Both must
be on the same network, one that lets devices reach each other.

- The QR code opens the camera page (`server/web/camera.html`), which has to come from an `https` site because
  browsers allow the camera only there. It's published at
  https://yabberyabber.github.io/odometry-oracle/ from this repo's `index.html`, a copy of that file. After
  changing it, copy it there and push. A test checks that they match.
- The code also holds this computer's address, a password and its key's fingerprint, in the part of the
  link that isn't sent to the site. With those the phone connects straight to the computer, over WebRTC.
  Pictures don't leave the network. `server/link.py` explains how.
- Both pages have the same buttons. Before mounting the phone, tap **Start camera** on it once and allow access,
  because only the phone can give that permission. After that, use the laptop's.
- **Start measuring** is only on the laptop: nothing counts until then, so the phone can move while it's being mounted.
- Treat the QR code as a password: whoever has it can send pictures. It stays valid over restarts, so
  a mounted phone reconnects by itself. For a new one, delete `link.json` in the data volume and restart.
- The code and pictures are shown only on this computer. `BIND=0.0.0.0` shows them to the whole network.
- The `odometry-oracle-data` volume keeps `link.json`, `frames.jsonl` (one line per picture, and what the
  phone reports about its camera) and saved pictures.

## Comparing with the robot

1. Enter the team number or address under **Robot's odometry**. The list shows every `Pose2d` and `Pose3d` that
   the robot publishes, and the likeliest is
   picked. Choose the one from wheels and gyro only, not one that includes vision.
2. **Start measuring**, let the robot stand for 3 seconds, make one movement, let it stand for 3 seconds, and
   **Stop measuring**. The board must stay in view.
3. Begin with a slow spin of a full turn, which shows where the board sits on the robot. Then make straight, slow
   runs in several directions. First nudge the robot in the direction of the run, because wheels that have to
   turn at the start scrub.

The difference is odometry minus camera. Take distances only from straight runs: a spin really finds the point that the
robot pivots about, which can be a few cm from its middle.

Each run is a folder in the data volume's `runs`: `run.json`, and `samples.jsonl` with every board position (as corners in
pixels) and every odometry value, on one clock. The page also offers it for AdvantageScope, as
`/Oracle/camera` and `/Oracle/odometry`.

Agents can do all this but drive, over MCP:

    claude mcp add --transport http odometry-oracle http://localhost:8461/mcp

## Lens calibration

Without it distances may be off by 3%. Save 20 or more pictures of the board all over the view, at several heights and tilts, then:

    docker run --rm -v "$PWD:/w:ro" -v FOLDER_OF_PICTURES:/p:ro -v odometry-oracle-data:/data odometry-oracle:dev python /w/calibrate.py /p /data/lens.json

## Development

To try a changed page before publishing it, without the camera:

    BIND=0.0.0.0 PAGE=http://<this computer's address>:8461/camera ./run.sh

Tests:

    printf 'FROM odometry-oracle:dev\nUSER root\nRUN pip install -q pytest\n' | docker build -q -t odometry-oracle:test -
    docker run --rm -v "$PWD:/w:ro" -w /w odometry-oracle:test python -m pytest -q -p no:cacheprovider tests

`tests/sim_check.py HOST` tries everything against the robot simulator, with drawn camera pictures. It's written for
Team 973's 2027 robot code: another robot needs other topic names and joystick axes. To have an error to find, change the wheel
radius in the simulated physics only, and give the error in percent as the second argument. The simulator
crashes when the check's fake driver station disconnects, so restart it each time.
