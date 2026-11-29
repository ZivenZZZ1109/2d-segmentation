import unittest

import numpy as np

from seg2d.copy_paste import paste_instance


class PasteTests(unittest.TestCase):
    def setUp(self):
        self.donor = np.arange(60, dtype="uint8").reshape(4, 5, 3)
        self.instance = np.zeros((4, 5), bool)
        self.instance[1:3, 1:3] = [[True, False], [True, True]]
        self.target = np.full((3, 4, 3), 91, dtype="uint8")
        self.labels = np.zeros((3, 4), dtype="uint8")
        self.labels[1, 3] = 2  # In the bounding box, outside the stencil.

    def paste(self, **kw):
        return paste_instance(self.donor, self.instance, self.target, self.labels,
                              **({"class_id": 1, "top": 1, "left": 2} | kw))

    def test_rgb_labels_and_hole_share_exact_footprint(self):
        original = self.target.copy(), self.labels.copy()
        rgb, labels, pixels = self.paste()
        self.assertEqual(pixels, 3)
        yy, xx = np.nonzero(self.instance)
        dest = (yy, xx + 1)
        np.testing.assert_array_equal(rgb[dest], self.donor[yy, xx])
        expected = self.labels.copy()
        expected[dest] = 1
        np.testing.assert_array_equal(labels, expected)
        np.testing.assert_array_equal(rgb[labels != 1], self.target[labels != 1])
        np.testing.assert_array_equal(self.target, original[0])
        np.testing.assert_array_equal(self.labels, original[1])

    def test_overlap_rejected(self):
        self.labels[2, 2] = 3
        with self.assertRaisesRegex(ValueError, "overwrite"):
            self.paste()

    def test_empty_and_invalid_masks(self):
        self.instance[:] = False
        with self.assertRaisesRegex(ValueError, "empty"):
            self.paste()
        self.instance = self.instance.astype("uint8")
        with self.assertRaisesRegex(ValueError, "boolean"):
            self.paste()

    def test_coordinates_and_label_range(self):
        for kwargs in ({"top": -1}, {"left": 3}, {"top": 1.5}, {"class_id": 256}, {"class_id": 0}):
            with self.subTest(**kwargs), self.assertRaises(ValueError):
                self.paste(**kwargs)
