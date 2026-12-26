"""Depth from the robot's tower camera (ZED 2i), computed here on duplo; ``real/zed_sender.py`` on the robot connects.

    $PY scripts/zed_depth_server.py [--scale 0.5] [--view] [--save DIR]       # listens on 127.0.0.1:5556
    ssh -R 5556:127.0.0.1:5556 steve 'cd ~/Usama/policy && python3 zed_sender.py'

--save: the newest frame every --every seconds, MS.npz (``left`` BGR, ``depth`` [m], ``K``, ``stamp`` [s, robot clock])
and MS.png (image and depth side by side); MS is the capture time in ms, so names sort by time across reconnects.
Measured live 2026-12-26: 5.6 images/s, 220 ms from capture to depth; with --scale 0.5 12 images/s, 130 ms.
For use in a program: ``steve_il.perception.zed_depth``.
"""

import argparse
import socket
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))
sys.path.insert(0, str(ROOT / "real"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import wire  # noqa: E402
from steve_il.perception.zed_depth import Rectifier, StereoDepth, colour_depth  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
parser.add_argument("--port", type=int, default=5556)
parser.add_argument("--scale", type=float, default=1.0, help="1.0: 5.6 images/s live, 0.5: 12, a little less exact")
parser.add_argument("--view", action="store_true", help="a window with the image and the depth (q: quit)")
parser.add_argument("--save", type=Path)
parser.add_argument("--every", type=float, default=1.0)
args = parser.parse_args()


def run(conn: socket.socket, rectify: Rectifier, stereo: StereoDepth) -> None:
    done, count, busy, t0, saved = -1, 0, 0.0, time.monotonic(), 0.0
    while True:
        wire.send(conn, done=done)
        msg = wire.recv(conn)
        t = time.monotonic()
        left, right = rectify(cv2.imdecode(msg["jpeg"], cv2.IMREAD_COLOR))
        depth = stereo(left, right)
        done, count, busy = int(msg["index"]), count + 1, busy + time.monotonic() - t
        if args.save and time.monotonic() - saved > args.every:
            saved = time.monotonic()
            name = str(round(1000 * float(msg["stamp"])))
            np.savez(args.save / f"{name}.npz", left=left, depth=depth, K=stereo.K, stamp=msg["stamp"])
            cv2.imwrite(str(args.save / f"{name}.png"), np.hstack([left, colour_depth(depth)]))
        if args.view:
            cv2.imshow("ZED 2i: image | depth (red 0.4 m, blue 3 m)",
                       cv2.resize(np.hstack([left, colour_depth(depth)]), None, fx=0.6, fy=0.6))
            if cv2.waitKey(1) == ord("q"):
                raise SystemExit
        if time.monotonic() - t0 > 5:
            print(f"{count / (time.monotonic() - t0):.1f} depth images/s, {1000 * busy / count:.0f} ms each, "
                  f"valid {100 * (depth > 0).mean():.0f} %", flush=True)
            count, busy, t0 = 0, 0.0, time.monotonic()


def main() -> None:
    if args.save:
        args.save.mkdir(parents=True, exist_ok=True)
    rectify = Rectifier()
    stereo = StereoDepth(rectify, scale=args.scale)
    blank = np.zeros((720, 1280, 3), np.uint8)
    for _ in range(3):  # the first runs are slow
        stereo(blank, blank)
    with socket.create_server(("127.0.0.1", args.port)) as server:
        while True:
            print(f"waiting for zed_sender.py on port {args.port}", flush=True)
            conn, _ = server.accept()
            with conn:
                conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                try:
                    run(conn, rectify, stereo)
                except ConnectionError as e:
                    print(f"sender gone: {e}", flush=True)


if __name__ == "__main__":
    main()
