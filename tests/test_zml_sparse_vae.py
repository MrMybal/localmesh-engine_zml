import unittest

import numpy as np

from localmesh_engine.zml_sparse_vae import aligned_guide, downsample, guide_from_children, neighbors, upsample


class SparseVaeGeometryTests(unittest.TestCase):
    def test_neighbors_keep_axis_order_at_an_edge(self):
        xy = np.array([[0, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]], dtype=np.int32)
        indices = neighbors(xy)
        self.assertEqual(indices[0, 13], 0)
        self.assertEqual(indices[0, 22], 1)
        self.assertEqual(indices[0, 16], 2)
        self.assertEqual(indices[0, 4], len(xy))

    def test_spatial_channel_order_matches_checkpoint(self):
        xyz = np.array([[0, 0, 1, 0], [0, 2, 0, 1], [0, 1, 0, 1]], dtype=np.int32)
        features = np.array([[6], [8], [9]], dtype=np.float32)
        coords, packed, rows, taps = downsample(xyz, features, -features)
        expected_coords = np.array([[0, 0, 0, 0], [0, 1, 0, 0]], dtype=np.int32)
        np.testing.assert_array_equal(coords, expected_coords)
        np.testing.assert_array_equal(rows, [0, 1, 0])
        np.testing.assert_array_equal(taps, [2, 4, 5])
        np.testing.assert_array_equal(packed[0, :8], [0, 0, 6, 0, 0, 9, 0, 0])

        guide = guide_from_children(xyz)
        active = aligned_guide(coords[::-1], guide)
        new_coords, merged = upsample(coords[::-1], packed[::-1, :8], packed[::-1, 8:], active)
        np.testing.assert_array_equal(new_coords, xyz[[1, 0, 2]])
        np.testing.assert_array_equal(merged[:, 0], features[[1, 0, 2], 0])
        np.testing.assert_array_equal(merged[:, 1], -merged[:, 0])


if __name__ == "__main__":
    unittest.main()
