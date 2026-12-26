#!/usr/bin/env python3
"""Runs on the robot PC: sends the tower camera's (ZED 2i) stereo images to duplo, which computes the depth
(``scripts/zed_depth_server.py``). No ROS and no ZED SDK: the SDK needs an NVIDIA GPU, which this PC does not have.

    ssh -R 5556:127.0.0.1:5556 steve            # from duplo, with the server running there
    cd ~/Usama/policy && python3 zed_sender.py

The camera streams 2560 x 720 (left | right, raw YUYV) all the time and a thread keeps the newest frame. The server asks
for a frame when it is free (a message with ``done``, the index of the frame it finished, -1 at first); only then is one
encoded and sent, so a slow server gets fewer frames, never old ones. ``stamp`` is the capture time on this PC's clock
(the clock of the ROS topics).

The first opens after the camera was plugged in made it drop off USB and come back ~1 s later (2026-12-26), so opening is
retried, and a camera or server that goes away is waited for.
"""

import argparse
import socket
import threading
import time

import cv2
import numpy as np

import wire

DEVICE = "/dev/v4l/by-id/usb-Technologies__Inc._ZED_2i_OV0001-video-index0"
WIDTH, HEIGHT = 2560, 720  # both eyes


class Camera(threading.Thread):
    def __init__(self, device: str, fps: int):
        super().__init__(daemon=True)
        self.device, self.fps = device, fps
        self.new = threading.Condition()
        self.stop = threading.Event()
        self.frame, self.stamp, self.index = None, 0.0, -1

    def _open(self):
        cap = cv2.VideoCapture(self.device, cv2.CAP_V4L2)
        if not cap.isOpened():
            return None
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"YUYV"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
        cap.set(cv2.CAP_PROP_FPS, self.fps)
        cap.set(cv2.CAP_PROP_CONVERT_RGB, 0)
        got = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if got != (WIDTH, HEIGHT):
            cap.release()
            raise SystemExit(f"the camera gives {got}, not {(WIDTH, HEIGHT)}: not the ZED?")
        return cap

    def run(self):
        while not self.stop.is_set():
            cap = self._open()
            if cap is None:
                print("camera does not open, trying again", flush=True)
                time.sleep(0.5)
                continue
            print("camera open", flush=True)
            while not self.stop.is_set():
                ok, raw = cap.read()
                if not ok or raw.size != WIDTH * HEIGHT * 2:
                    break
                # the driver stamps the frame on the monotonic clock
                stamp = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000 - time.monotonic() + time.time()
                with self.new:
                    self.frame, self.stamp, self.index = raw.reshape(HEIGHT, WIDTH, 2), stamp, self.index + 1
                    self.new.notify_all()
            print("camera closed" if self.stop.is_set() else "camera lost", flush=True)
            cap.release()

    def newest(self, after: int):
        """The newest frame, once it is newer than ``after``: (index, stamp, YUYV)."""
        with self.new:
            while not self.new.wait_for(lambda: self.index > after, timeout=5):
                print("no new camera frame for 5 s", flush=True)
            return self.index, self.stamp, self.frame


def serve(sock: socket.socket, camera: Camera, quality: int) -> None:
    sent, last, count, delays, size, t0 = {}, -1, 0, [], 0, time.monotonic()
    while True:
        done = int(wire.recv(sock)["done"])
        if done in sent:
            delays.append(time.time() - sent.pop(done))
        last, stamp, raw = camera.newest(last)
        jpeg = cv2.imencode(".jpg", cv2.cvtColor(raw, cv2.COLOR_YUV2BGR_YUYV), [cv2.IMWRITE_JPEG_QUALITY, quality])[1]
        wire.send(sock, index=last, stamp=stamp, jpeg=jpeg.ravel())
        sent = {last: stamp}
        count, size = count + 1, size + jpeg.size
        if time.monotonic() - t0 > 5:
            dt = time.monotonic() - t0
            delay = f"{1000 * np.median(delays):.0f} ms (max {1000 * max(delays):.0f})" if delays else "-"
            print(f"{count / dt:.1f} frames/s, {size * 8e-6 / dt:.0f} Mbit/s, capture to depth done {delay}", flush=True)
            count, delays, size, t0 = 0, [], 0, time.monotonic()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=5556)
    p.add_argument("--device", default=DEVICE)
    p.add_argument("--fps", type=int, default=30, choices=(15, 30))
    p.add_argument("--quality", type=int, default=95, help="JPEG quality")
    args = p.parse_args()
    camera = Camera(args.device, args.fps)
    camera.start()
    try:
        connect(args, camera)
    except KeyboardInterrupt:
        pass
    finally:  # close the camera before Python exits: a thread cut off inside read() crashes it
        camera.stop.set()
        camera.join(timeout=12)


def connect(args, camera: Camera) -> None:
    while True:
        try:
            with socket.create_connection((args.host, args.port), timeout=5) as sock:
                sock.settimeout(30)
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                print("connected to the server", flush=True)
                serve(sock, camera, args.quality)
        except OSError as e:  # refused, closed, timed out
            print(f"server: {e}; trying again", flush=True)
            time.sleep(1.0)


if __name__ == "__main__":
    main()
