"""real/zed_view.py without the camera: 15 pictures a second, each ``DELAY`` s old when it can be had. A picture is only the time it
was taken: fake_robot.py's policy server looks up where the robot was then."""
import time

import numpy as np

RATE, DELAY = 15, 0.12


class Tower:
    def __init__(self, exposure=None):
        pass

    def shot(self):
        taken = np.floor((time.monotonic() - DELAY) * RATE) / RATE
        return np.frombuffer(np.float64(taken).tobytes(), np.uint8).copy(), float(taken)

    def get(self):
        return self.shot()[0]

    def close(self):
        pass
