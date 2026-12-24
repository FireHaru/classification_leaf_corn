"""Tests for API responses and result display helpers."""
from base64 import b64encode
from io import BytesIO
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inference import AnalysisInput, CLASS_NAMES, NO_RESULT_MESSAGES, NoLeafDetectedError, analyze
from images import HEALTHY_COLOR, DISEASE_COLOR, make_overlay
from result_views import BACKGROUND_COLOR, mask_image, pixel_statistics, validate_probabilities


class ResultViewsTests(unittest.TestCase):
    def test_analysis_uploads_image_and_uses_api_prediction(self):
        source = AnalysisInput(Image.new("RGB", (3, 2)), "leaf.png")
        mask = np.array([[0, 1, 2], [0, 1, 1]], dtype=np.uint8)
        with BytesIO() as buffer:
            Image.fromarray(mask).save(buffer, format="PNG")
            encoded_mask = b64encode(buffer.getvalue()).decode("ascii")

        with patch("inference.requests.post") as post:
            post.return_value.json.return_value = {
                "status": "ok", "disease_label": "Blight", "confidence": .85,
                "mask_png_base64": encoded_mask,
            }
            result = analyze(source)
        self.assertEqual(result.disease_label, "Blight")
        self.assertEqual(result.confidence, .85)
        np.testing.assert_array_equal(result.segmentation_mask, mask)
        _, image_bytes, content_type = post.call_args.kwargs["files"]["image"]
        self.assertEqual(content_type, "image/png")
        with Image.open(BytesIO(image_bytes)) as sent_image:
            self.assertEqual(sent_image.size, source.image.size)

    def test_api_no_leaf_is_not_a_prediction(self):
        for status in ("not_corn", "unsure", "no_leaf"):
            with self.subTest(status=status), patch("inference.requests.post") as post:
                post.return_value.json.return_value = {"status": status}
                with self.assertRaisesRegex(NoLeafDetectedError, NO_RESULT_MESSAGES[status]) as caught:
                    analyze(AnalysisInput(Image.new("RGB", (3, 2)), "upload.png"))
                self.assertEqual(caught.exception.status, status)

    def test_missing_probabilities_are_not_invented(self):
        self.assertIsNone(validate_probabilities(None, "Healthy", .8))

    def test_invalid_probabilities_rejected(self):
        for values in [{"Healthy": .8}, dict(zip(CLASS_NAMES, (.8, .3, .1, .1))),
                       dict(zip(CLASS_NAMES, (.2, .7, .05, .05))),
                       dict(zip(CLASS_NAMES, (.8, float('nan'), .1, .1)))]:
            with self.subTest(values=values), self.assertRaises(ValueError):
                validate_probabilities(values, "Healthy", .8)

    def test_mask_palette_and_original_dimensions(self):
        image = Image.new("RGB", (3, 1), (10, 20, 30))
        mask = np.array([[0, 1, 2]], dtype=np.uint8)
        rendered = mask_image(mask, image)
        self.assertEqual(rendered.size, image.size)
        self.assertEqual(list(rendered.getdata()), [BACKGROUND_COLOR, HEALTHY_COLOR, DISEASE_COLOR])
        self.assertEqual(make_overlay(image, mask).getpixel((0, 0)), image.getpixel((0, 0)))

    def test_statistics_excludes_background(self):
        image = Image.new("RGB", (3, 2))
        stats = pixel_statistics(np.array([[0, 0, 1], [1, 2, 2]]), image)
        self.assertEqual((stats['background'], stats['healthy'], stats['diseased']), (2, 2, 2))
        self.assertEqual(stats['total'], 6)
        self.assertEqual(stats['diseased_area_ratio'], .5)

    def test_no_leaf_and_healthy_are_distinct(self):
        image = Image.new("RGB", (2, 2))
        self.assertIsNone(pixel_statistics(np.zeros((2, 2)), image)['diseased_area_ratio'])
        self.assertEqual(pixel_statistics(np.ones((2, 2)), image)['diseased_area_ratio'], 0)

    def test_bad_mask_rejected(self):
        image = Image.new("RGB", (2, 2))
        for mask in (np.zeros((3, 2)), np.full((2, 2), 4), np.full((2, 2), 1.5)):
            with self.assertRaises(ValueError):
                pixel_statistics(mask, image)


if __name__ == '__main__':
    unittest.main()
