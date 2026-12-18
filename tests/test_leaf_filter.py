import unittest

import numpy as np

from inference import filter_main_leaves


class LeafFilterTests(unittest.TestCase):
    def test_rejects_small_high_confidence_region(self):
        image = np.full((128, 128, 3), 180, dtype=np.uint8)
        probabilities = np.zeros((128, 128, 5), dtype=np.float32)
        probabilities[..., 0] = 1
        probabilities[60:69, 60:69] = (0.04, 0.0, 0.0, 0.0, 0.96)

        mask, kept, _ = filter_main_leaves(image, probabilities)

        self.assertFalse(mask.any())
        self.assertEqual(kept, [])

    def test_primary_region_must_have_sufficient_model_support(self):
        image = np.full((128, 128, 3), 180, dtype=np.uint8)
        probabilities = np.zeros((128, 128, 5), dtype=np.float32)
        probabilities[..., 0] = 1
        region = np.s_[24:96, 40:88]
        probabilities[region] = (0.38, 0.62, 0.0, 0.0, 0.0)

        mask, kept, _ = filter_main_leaves(image, probabilities)
        self.assertFalse(mask.any())
        self.assertEqual(kept, [])

        probabilities[region] = (0.04, 0.96, 0.0, 0.0, 0.0)
        mask, kept, _ = filter_main_leaves(image, probabilities)
        self.assertTrue(mask[64, 64])
        self.assertEqual(len(kept), 1)

    def test_leaf_coverage_must_reach_three_and_a_half_percent(self):
        image = np.full((100, 100, 3), 180, dtype=np.uint8)
        probabilities = np.zeros((100, 100, 5), dtype=np.float32)
        probabilities[..., 0] = 1
        probabilities[30:44, 30:54] = (0.04, 0.96, 0.0, 0.0, 0.0)

        mask, kept, _ = filter_main_leaves(image, probabilities)
        self.assertFalse(mask.any())
        self.assertEqual(kept, [])

        probabilities[30:44, 54] = (0.04, 0.96, 0.0, 0.0, 0.0)
        mask, kept, _ = filter_main_leaves(image, probabilities)
        self.assertEqual(int(mask.sum()), 350)
        self.assertEqual(len(kept), 1)
