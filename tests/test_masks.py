"""The masks image mode (policy.data): the 3-channel encoding and the real-pipeline noise. Needs torch."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "source"))

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None

if torch is not None:
    from steve_il.collect import dataset as ds
    from steve_il.policy import data as pdata
    from steve_il.robots import wrist_camera as wcam


@unittest.skipIf(torch is None, "needs torch")
class MaskImageTest(unittest.TestCase):
    def scene(self, n=4, h=24, w=32):
        mask = torch.zeros((n, h, w), dtype=torch.uint8)
        mask[:, 12:, :] = ds.MASK_TABLE
        mask[:, 14:18, 10:14] = ds.MASK_CUBE
        depth = torch.full((n, h, w), 900, dtype=torch.int32)
        depth[:, :12] = 3000  # the room behind the table, beyond DEPTH_MAX
        return mask, depth

    def test_encoding(self):
        mask, depth = self.scene()
        x = pdata.mask_image_tensor(mask, depth)
        self.assertEqual(tuple(x.shape), (4, 3, 24, 32))
        self.assertTrue(torch.equal(x[:, 0] > 0, mask == ds.MASK_CUBE))
        self.assertTrue(torch.equal(x[:, 1] > 0, mask == ds.MASK_TABLE))
        self.assertTrue((x[:, 2][mask == 0] == 0).all())  # no depth outside the masks
        self.assertAlmostEqual(float(x[0, 2, 20, 0]), 1 - 0.9 / wcam.DEPTH_MAX, places=5)
        self.assertTrue(((x >= 0) & (x <= 1)).all())

    def test_noise(self):
        mask, depth = self.scene(n=400)
        g = torch.Generator().manual_seed(0)
        m, d = pdata.mask_noise(mask, depth, generator=g)
        self.assertEqual(m.shape, mask.shape)
        self.assertEqual(d.dtype, torch.int32)
        self.assertTrue(set(m.unique().tolist()) <= {0, ds.MASK_TABLE, ds.MASK_CUBE})
        cube = (m == ds.MASK_CUBE).flatten(1).sum(1)
        missed = (cube == 0).float().mean().item()
        self.assertGreater(missed, 0.0)  # some frames lose the cube ...
        self.assertLess(missed, 0.15)  # ... most keep it
        self.assertFalse(torch.equal(m, mask))  # edges moved
        self.assertGreater((d == 0).float().mean().item(), pdata.DEPTH_DROPOUT / 2)  # holes
        ok = (d > 0) & (depth > 0)
        self.assertLess(((d - depth).abs()[ok].float()).median().item(), 30)  # noise of a few mm at 0.9 m

    def test_target_encoding(self):
        mask, depth = self.scene()
        mask[:, 13:16, 20:23] = ds.MASK_TARGET
        x = pdata.masks_tensor("masks_target", mask, depth)
        self.assertEqual(tuple(x.shape), (4, 4, 24, 32))  # cube, target, table, depth
        self.assertTrue(torch.equal(x[:, 0] > 0, mask == ds.MASK_CUBE))
        self.assertTrue(torch.equal(x[:, 1] > 0, mask == ds.MASK_TARGET))
        self.assertTrue(torch.equal(x[:, 2] > 0, mask == ds.MASK_TABLE))
        self.assertTrue((x[:, 3][mask == ds.MASK_TARGET] > 0).all())  # depth inside the target too
        self.assertTrue(torch.equal(pdata.masks_tensor("masks", mask, depth)[:, :2], x[:, [0, 2]]))
        self.assertEqual(pdata.IMAGE_MODES["masks_target"], 4)
        with self.assertRaises(ValueError):
            pdata.masks_tensor("rgbd", mask, depth)

    def test_target_noise(self):
        mask, depth = self.scene(n=400)
        mask[:, 13:16, 20:23] = ds.MASK_TARGET
        g = torch.Generator().manual_seed(0)
        m, _ = pdata.mask_noise(mask, depth, generator=g, target=True)
        target = (m == ds.MASK_TARGET).flatten(1).sum(1)
        self.assertGreater((target == 0).float().mean().item(), 0.0)  # sometimes missed
        self.assertLess((target == 0).float().mean().item(), 0.15)
        # without a target in the task: no red blobs appear
        plain, depth2 = self.scene(n=400)
        m2, _ = pdata.mask_noise(plain, depth2, generator=torch.Generator().manual_seed(0))
        self.assertFalse((m2 == ds.MASK_TARGET).any())

    def test_grow(self):
        x = torch.zeros((1, 9, 9), dtype=torch.bool)
        x[0, 3:6, 3:6] = True
        self.assertEqual(int(pdata._grow(x, 1).sum()), 25)
        self.assertEqual(int(pdata._grow(x, -1).sum()), 1)
        self.assertTrue(torch.equal(pdata._grow(x, 0), x))


if __name__ == "__main__":
    unittest.main()
