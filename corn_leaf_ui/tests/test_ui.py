"""Behavioural checks for the interface milestone, not model accuracy tests."""
from io import BytesIO
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
from streamlit.testing.v1 import AppTest

UI_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(UI_DIR))
from images import decode_upload, diseased_ratio, make_overlay, validate_mask
from inference import CLASS_NAMES, DISPLAY_NAMES, AnalysisResult, NoLeafDetectedError


def png_bytes():
    buffer = BytesIO()
    Image.new("RGB", (40, 30), "green").save(buffer, format="PNG")
    return buffer.getvalue()


class ImageContractTests(unittest.TestCase):
    def test_upload_converts_grayscale_and_exif_orientation(self):
        buffer = BytesIO()
        image = Image.new("L", (40, 30), 128)
        exif = Image.Exif()
        exif[274] = 6
        image.save(buffer, format="JPEG", exif=exif)
        result = decode_upload(buffer.getvalue(), "leaf.JPG")
        self.assertEqual(result.mode, "RGB")
        self.assertEqual(result.size, (30, 40))

    def test_rejects_corrupt_unsupported_empty_and_oversized_uploads(self):
        for data, name in [(b"", "a.png"), (b"invalid", "a.jpg"), (png_bytes(), "a.gif"),
                           (b"x" * (10 * 1024 * 1024 + 1), "a.png")]:
            with self.subTest(name=name, size=len(data)), self.assertRaises(ValueError):
                decode_upload(data, name)
        with patch("images.MAX_PIXELS", 100), self.assertRaises(ValueError):
            decode_upload(png_bytes(), "large.png")

    def test_rejects_disguised_image_format(self):
        buffer = BytesIO()
        Image.new("RGB", (4, 4)).save(buffer, "BMP")
        with self.assertRaises(ValueError):
            decode_upload(buffer.getvalue(), "fake.png")

    def test_transparent_pixels_composited_on_white(self):
        buffer = BytesIO()
        Image.new("RGBA", (2, 2), (0, 0, 0, 0)).save(buffer, "PNG")
        self.assertEqual(decode_upload(buffer.getvalue(), "a.png").getpixel((0, 0)), (255, 255, 255))

    def test_ratio_excludes_background_and_handles_no_leaf(self):
        self.assertEqual(diseased_ratio(np.array([[0, 0, 1], [1, 2, 2]])), .5)
        self.assertIsNone(diseased_ratio(np.zeros((2, 3))))

    def test_overlay_alignment_background_and_invalid_masks(self):
        image = Image.new("RGB", (3, 2), (10, 20, 30))
        mask = np.array([[0, 1, 2], [2, 1, 0]])
        overlay = make_overlay(image, mask)
        self.assertEqual(overlay.size, image.size)
        self.assertEqual(overlay.getpixel((0, 0)), image.getpixel((0, 0)))
        self.assertNotEqual(overlay.getpixel((2, 0)), image.getpixel((2, 0)))
        for invalid in [np.zeros((3, 2)), np.array([[0, 1, 2], [1, 2, 255]]),
                        np.array([[0, 1, 2], [1, 2, 1.5]])]:
            with self.subTest(mask=invalid), self.assertRaises(ValueError):
                validate_mask(invalid, image)

class AppFlowTests(unittest.TestCase):
    def app(self):
        at = AppTest.from_file(str(UI_DIR / "analysis_ui.py"), default_timeout=10).run()
        self.assertEqual(len(at.exception), 0)
        return at

    def load_fixture(self, at):
        at.file_uploader[0].upload("leaf.png", png_bytes(), "image/png").run()

    def show_prediction(self, at, label="Common_Rust"):
        self.load_fixture(at)
        mask = np.ones((30, 40), dtype=np.uint8)
        if label != "Healthy":
            mask[:3] = 2
        with patch("inference.analyze", return_value=AnalysisResult(label, .9, mask)):
            at.button(key="analyze").click().run()
        self.assertEqual(len(at.exception), 0)
        self.assertEqual(at.session_state["status"], "success")

    def test_initial_state_and_predictions_for_four_classes(self):
        at = self.app()
        self.assertFalse(any(button.key == "sample_preview" for button in at.button))
        self.assertFalse(any(button.key == "analyze" for button in at.button))
        self.assertEqual(at.session_state["status"], "empty")
        for label in CLASS_NAMES:
            self.show_prediction(at, label)
            self.assertEqual(len(at.warning), 0)
            self.assertEqual(at.metric[0].value, DISPLAY_NAMES[label])
            self.assertEqual(len(at.metric), 2)
            self.assertFalse(at.button(key="analyze").disabled)
            self.assertEqual(at.metric[1].value == "0,0%", label == "Healthy")

    def test_removing_and_replacing_image_clears_old_results(self):
        at = self.app()
        self.show_prediction(at)
        at.button(key="remove").click().run()
        self.assertIsNone(at.session_state["source"])
        self.assertIsNone(at.session_state["result"])
        self.assertFalse(any(button.key == "analyze" for button in at.button))
        self.show_prediction(at)
        at.file_uploader[0].upload("own.png", png_bytes(), "image/png").run()
        self.assertIsNone(at.session_state["result"])
        self.assertEqual(at.session_state["source"].name, "own.png")
        self.assertEqual(at.session_state["status"], "ready")
        with patch("inference.analyze", side_effect=NoLeafDetectedError("Chưa xác định được vùng lá.")):
            at.button(key="analyze").click().run()
        self.assertEqual(at.session_state["status"], "error")
        self.assertIn("Chưa xác định được vùng lá", at.error[0].value)
        self.assertEqual(len(at.metric), 0)

    def test_corrupt_upload_clears_previous_image_and_results(self):
        at = self.app()
        self.show_prediction(at)
        at.file_uploader[0].upload("broken.jpg", b"not an image", "image/jpeg").run()
        self.assertIsNone(at.session_state["source"])
        self.assertIsNone(at.session_state["result"])
        self.assertEqual(at.session_state["status"], "error")
        self.assertFalse(any(button.key == "analyze" for button in at.button))
        self.assertIn("Không đọc được", at.error[0].value)
        self.load_fixture(at)
        self.assertEqual(at.session_state["status"], "ready")
        self.assertEqual(len(at.error), 0)

    def test_loading_disables_controls_then_calls_adapter(self):
        at = self.app()
        self.load_fixture(at)
        observed = []
        rendered_buttons = {}
        import streamlit as st
        actual_button = st.button

        def record_button(*args, **kwargs):
            rendered_buttons[kwargs.get("key")] = kwargs.get("disabled", False)
            return actual_button(*args, **kwargs)

        def check_loading(source):
            observed.append((at.session_state["status"], rendered_buttons["analyze"],
                             rendered_buttons["remove"]))
            self.assertEqual(source.name, "leaf.png")
            return AnalysisResult("Common_Rust", .9, None)

        with patch("inference.analyze", side_effect=check_loading), patch("streamlit.button", side_effect=record_button):
            at.button(key="analyze").click().run()
        self.assertEqual(observed, [("loading", True, True)])
        self.assertEqual(at.session_state["status"], "success")

    def test_pipeline_failure_is_visible_and_retry_recovers(self):
        at = self.app()
        self.load_fixture(at)
        with patch("inference.analyze", side_effect=RuntimeError("simulated pipeline failure")):
            at.button(key="analyze").click().run()
        self.assertEqual(at.session_state["status"], "error")
        self.assertIn("Phân tích thất bại", at.error[0].value)
        self.assertFalse(at.button(key="analyze").disabled)
        self.assertIsNone(at.session_state["result"])
        with patch("inference.analyze", return_value=AnalysisResult("Common_Rust", .9, None)):
            at.button(key="analyze").click().run()
        self.assertEqual(at.session_state["status"], "success")

    def test_wrong_mask_frame_cannot_render_as_success(self):
        at = self.app()
        self.load_fixture(at)
        result = AnalysisResult("Common_Rust", .9, np.zeros((10, 10), dtype=np.uint8))
        with patch("inference.analyze", return_value=result):
            at.button(key="analyze").click().run()
        self.assertEqual(at.session_state["status"], "error")
        self.assertIn("kích thước", at.error[0].value)
        self.assertEqual(len(at.metric), 0)

    def test_can_analyze_again_after_success(self):
        at = self.app()
        self.show_prediction(at)

        with patch(
            "inference.analyze",
            return_value=AnalysisResult("Healthy", .95, None),
        ):
            at.button(key="analyze").click().run()

        self.assertEqual(
            at.session_state["status"],
            "success",
        )

        self.assertEqual(
            at.metric[0].value,
            DISPLAY_NAMES["Healthy"],
        )


if __name__ == "__main__":
    unittest.main()
