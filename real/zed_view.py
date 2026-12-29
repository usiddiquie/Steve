"""The tower's ZED 2i for a policy bridge: the newest stereo image as a JPEG, encoded in a thread of its own."""
import threading
import time

import cv2

import zed_exposure
import zed_sender

STALE = 0.5  # [s]


class Tower(threading.Thread):
    def __init__(self, exposure=None):
        """``exposure``: raw (exposure, gain) for as long as this lives, or None: automatic."""
        super().__init__(daemon=True)
        self.camera = zed_sender.Camera(zed_sender.DEVICE, 15)
        self.camera.start()
        self.newest, self.quit, self.sensors = None, threading.Event(), None
        if self.camera.newest(-1)[2] is None:
            raise RuntimeError('no image from the ZED')
        if exposure is not None:
            try:
                self.sensors = zed_exposure.Sensors()
                got = self.sensors.set(*exposure)
                if any(tuple(g) != tuple(exposure) for g in got):
                    raise RuntimeError(f'ZED exposure not set: {got}')
            except Exception:
                self.close()
                raise
        time.sleep(0.5)  # the frames exposed before that
        self.start()

    def run(self):
        last = -1
        while not self.quit.is_set():
            last, stamp, raw = self.camera.newest(last)
            jpeg = cv2.imencode('.jpg', cv2.cvtColor(raw, cv2.COLOR_YUV2BGR_YUYV), [cv2.IMWRITE_JPEG_QUALITY, 90])[1]
            self.newest = (jpeg.reshape(-1), stamp)

    def shot(self):
        """The newest JPEG and when it was taken (time.monotonic()), or None if there is none younger than STALE."""
        n = self.newest
        age = STALE + 1 if n is None else time.time() - n[1]
        return None if age > STALE else (n[0], time.monotonic() - age)

    def get(self):
        """The newest JPEG, or None."""
        n = self.shot()
        return None if n is None else n[0]

    def close(self):
        """The automatic exposure back on, the camera closed (before Python exits: zed_sender)."""
        self.quit.set()
        try:
            if self.sensors is not None:
                self.sensors.auto(True)
                self.sensors.close()
        finally:
            self.camera.stop.set()
            self.camera.join(timeout=12)
