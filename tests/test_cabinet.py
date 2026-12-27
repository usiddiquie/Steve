import sys
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "source"))
from steve_il.envs import cabinet as cab  # noqa: E402


class CabinetTest(unittest.TestCase):
    """Against what the user measured on 2026-12-27 [m]."""

    def test_outside(self):
        b = cab.body_boxes().values()
        lo, hi = ([f(c[k][i] for c in b) for i in range(3)] for f, k in ((min, 0), (max, 1)))
        self.assertAlmostEqual(hi[0] - lo[0], 1.20)
        self.assertAlmostEqual(hi[2], 0.935)
        self.assertAlmostEqual(cab.BLOCKS, 0.145)

    def test_open_space(self):
        """Right door fully open: 49 cm between its edge and the side panel, and it stops short of the left handle."""
        a, b = cab.door_box(True)
        self.assertAlmostEqual(cab.INNER - (b[0] - cab.TRAVEL), 0.49)
        self.assertGreater(a[0] - cab.TRAVEL, cab.handle_x(False) + cab.HANDLE_WIDTH / 2)

    def test_doors(self):
        (a, b), (c, d) = cab.door_box(True), cab.door_box(False)
        self.assertAlmostEqual(b[0] - a[0], 0.60)
        self.assertAlmostEqual(b[2] - a[2], 0.70)
        self.assertGreater(c[1], b[1])  # the left door runs behind the right one
        self.assertGreater(cab.SHELF_FRONT, d[1])  # and in front of the shelf
        self.assertGreaterEqual(d[0], a[0])  # closed: no slit

    def test_shelf(self):
        a, b = cab.body_boxes()["shelf"]
        self.assertAlmostEqual(b[2], 0.57)
        self.assertAlmostEqual(b[1] - a[1], 0.36)

    def test_handle(self):
        h = cab.handle_boxes()
        self.assertAlmostEqual(max(-y for y, *_ in h) + cab.HANDLE_BAR / 2, 0.03, delta=0.002)
        self.assertAlmostEqual(min(z - n / 2 for _, z, n, _ in h), 0.69, delta=0.005)

    def test_urdf(self):
        root = ET.fromstring(cab.urdf())
        self.assertEqual({j.get("name") for j in root.findall("joint")}, {"right_door_joint", "left_door_joint"})
        for box in root.iter("box"):
            self.assertTrue(all(float(v) > 0 for v in box.get("size").split()))


if __name__ == "__main__":
    unittest.main()
