"""Behavioural checks for the interface milestone, not model accuracy tests."""
from base64 import b64encode
from io import BytesIO
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from PIL import Image
from streamlit.testing.v1 import AppTest

UI_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(UI_DIR))
from images import decode_upload, diseased_ratio, make_overlay, validate_mask
from inference import CLASS_NAMES, DISEASE_MASK_LABELS, DISPLAY_NAMES, AnalysisResult, NoLeafDetectedError
from result_views import DISEASE_COLORS, lesion_overlay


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
        self.assertIsNotNone(at.session_state["batch"][0].result)

    def test_initial_state_and_predictions_for_four_classes(self):
        at = self.app()
        self.assertFalse(any(button.key == "sample_preview" for button in at.button))
        self.assertFalse(any(button.key == "analyze" for button in at.button))
        self.assertFalse(at.session_state["batch"])
        for label in CLASS_NAMES:
            self.show_prediction(at, label)
            self.assertEqual(len(at.warning), 0)
            self.assertEqual(at.metric[0].value, DISPLAY_NAMES[label])
            self.assertEqual(len(at.metric), 2)
            self.assertFalse(at.button(key="analyze").disabled)
            self.assertEqual(at.metric[1].value, "Chưa xác định" if label == "Healthy" else "10,0%")

    def test_no_supported_detection_does_not_claim_the_leaf_is_healthy(self):
        at = self.app()
        self.load_fixture(at)
        result = AnalysisResult(
            "Healthy", .62, np.full((30, 40), 1, dtype=np.uint8),
            disease_mask=np.full((30, 40), 1, dtype=np.uint8),
        )
        result.segmentation_mask[0, :2] = 2
        with patch("inference.analyze", return_value=result):
            at.button(key="analyze").click().run()

        self.assertIsNotNone(at.session_state["batch"][0].result)
        self.assertEqual(at.metric[0].value, "Chưa phát hiện bệnh")
        self.assertEqual(at.metric[1].value, "Chưa xác định")
        self.assertIn("gỉ sắt thường, đốm lá xám và cháy lá", at.info[0].value)
        self.assertEqual(len(at.get("image")), 1)
        self.assertEqual(len(at.get("download_button")), 0)
        self.assertEqual(len(at.expander), 0)

    def test_api_multidisease_payload_renders_each_detected_disease(self):
        at = self.app()
        self.load_fixture(at)
        mask = np.ones((30, 40), dtype=np.uint8)
        mask[:6] = DISEASE_MASK_LABELS["Common_Rust"]
        mask[6:9] = DISEASE_MASK_LABELS["Gray_Leaf_Spot"]
        grouped_mask = np.minimum(mask, 2)
        grouped_mask[9, :5] = 2

        encoded_masks = []
        for pixels in (grouped_mask, mask):
            with BytesIO() as buffer:
                Image.fromarray(pixels).save(buffer, format="PNG")
                encoded_masks.append(b64encode(buffer.getvalue()).decode("ascii"))

        payload = {
            "status": "ok", "disease_label": "Common_Rust", "confidence": .84,
            "active_diseases": ["Common_Rust", "Gray_Leaf_Spot"],
            "disease_stats": {
                "Common_Rust": {"area_pct": 20, "multi_prob_pct": 84, "present": True},
                "Gray_Leaf_Spot": {"area_pct": 10, "multi_prob_pct": 73, "present": True},
                "Blight": {"area_pct": .4, "multi_prob_pct": 32, "present": False},
            },
            "mask_png_base64": encoded_masks[0],
            "disease_mask_png_base64": encoded_masks[1],
        }
        with patch("inference.requests.post") as post:
            post.return_value.json.return_value = payload
            at.button(key="analyze").click().run()

        result = at.session_state["batch"][0].result
        self.assertIsNotNone(result)
        self.assertEqual(at.metric[1].value, "30,0%")
        table = next(item.proto.body for item in at.get("html") if 'class="disease-table"' in item.proto.body)
        for label, score, area in [("Common_Rust", "84,0%", "20,0%"), ("Gray_Leaf_Spot", "73,0%", "10,0%")]:
            self.assertRegex(table, rf'{DISPLAY_NAMES[label]}</th><td>{score}</td><td>{area}</td>')
        self.assertNotIn(DISPLAY_NAMES["Blight"], table)
        self.assertEqual(table.count('class="disease-swatch"'), 2)
        self.assertEqual(len(at.get("image")), 2)
        colors = {DISEASE_MASK_LABELS[label]: DISEASE_COLORS[label] for label in payload["active_diseases"]}
        with Image.open(BytesIO(result.output_png)) as output:
            expected = lesion_overlay(decode_upload(png_bytes(), "leaf.png"), mask, colors)
            self.assertEqual(output.format, "PNG")
            np.testing.assert_array_equal(output, expected)

    def test_removing_and_replacing_image_clears_old_results(self):
        at = self.app()
        self.show_prediction(at)
        at.button(key="remove").click().run()
        self.assertFalse(at.session_state["batch"])
        self.assertEqual(len(at.get("download_button")), 0)
        self.assertFalse(any(button.key == "analyze" for button in at.button))
        self.show_prediction(at)
        at.file_uploader[0].upload("own.png", png_bytes(), "image/png").run()
        (item,) = at.session_state["batch"]
        self.assertIsNone(item.result)
        self.assertEqual(item.name, "own.png")
        self.assertEqual(len(at.get("download_button")), 0)
        with patch("inference.analyze", side_effect=NoLeafDetectedError(
            "Ảnh này không phải lá ngô.", status="not_corn"
        )):
            at.button(key="analyze").click().run()
        notice = next(item.proto.body for item in at.get("html") if 'class="leaf-gate-notice"' in item.proto.body)
        self.assertIn("Ảnh này không phải lá ngô", notice)
        self.assertIn("chưa phân tích bệnh", notice)
        self.assertEqual(at.session_state["batch"][0].issue_status, "not_corn")
        self.assertEqual(len(at.error), 0)
        self.assertEqual(len(at.metric), 0)

    def test_corrupt_upload_clears_previous_image_and_results(self):
        at = self.app()
        self.show_prediction(at)
        at.file_uploader[0].upload("broken.jpg", b"not an image", "image/jpeg").run()
        self.assertFalse(at.session_state["batch"])
        self.assertEqual(len(at.get("download_button")), 0)
        self.assertFalse(any(button.key == "analyze" for button in at.button))
        self.assertIn("Không đọc được", at.text[0].value)
        self.load_fixture(at)
        self.assertEqual(at.session_state["batch"][0].name, "leaf.png")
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
            observed.append((at.session_state["busy"], rendered_buttons["analyze"],
                             rendered_buttons["remove"]))
            self.assertEqual(source.name, "leaf.png")
            return AnalysisResult("Common_Rust", .9, None)

        with patch("inference.analyze", side_effect=check_loading), patch("streamlit.button", side_effect=record_button):
            at.button(key="analyze").click().run()
        self.assertEqual(observed, [(True, True, True)])
        self.assertFalse(at.session_state["busy"])
        self.assertIsNotNone(at.session_state["batch"][0].result)

    def test_pipeline_failure_is_visible_and_retry_recovers(self):
        at = self.app()
        self.load_fixture(at)
        with patch("inference.analyze", side_effect=RuntimeError("simulated pipeline failure")):
            at.button(key="analyze").click().run()
        self.assertIn("Phân tích thất bại", at.error[0].value)
        self.assertFalse(at.button(key="analyze").disabled)
        self.assertIsNone(at.session_state["batch"][0].result)
        with patch("inference.analyze", return_value=AnalysisResult("Common_Rust", .9, None)):
            at.button(key="analyze").click().run()
        self.assertIsNotNone(at.session_state["batch"][0].result)

    def test_wrong_mask_frame_cannot_render_as_success(self):
        at = self.app()
        self.load_fixture(at)
        result = AnalysisResult("Common_Rust", .9, np.zeros((10, 10), dtype=np.uint8))
        with patch("inference.analyze", return_value=result):
            at.button(key="analyze").click().run()
        self.assertIsNone(at.session_state["batch"][0].result)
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

        self.assertIsNotNone(at.session_state["batch"][0].result)
        self.assertEqual(
            at.metric[0].value,
            DISPLAY_NAMES["Healthy"],
        )

    def test_batch_keeps_each_result_and_download_after_another_image_fails(self):
        at = self.app()
        with BytesIO() as buffer:
            Image.new("RGB", (40, 30), "green").save(buffer, format="JPEG")
            jpeg = buffer.getvalue()
        at.file_uploader[0].set_value([
            ("leaf.png", png_bytes(), "image/png"),
            ("broken.png", b"bad data", "image/png"),
            ("no-leaf.png", png_bytes(), "image/png"),
            ("leaf.jpg", jpeg, "image/jpeg"),
        ]).run()
        self.assertEqual(at.button(key="analyze").label, "Phân tích 3 ảnh")
        self.assertIn("broken.png", at.text[0].value)
        first_mask = np.full((30, 40), 2, dtype=np.uint8)
        last_mask = np.ones((30, 40), dtype=np.uint8)
        last_mask[0] = 2
        with patch("inference.analyze", side_effect=[
            AnalysisResult("Common_Rust", .9, first_mask),
            NoLeafDetectedError("Chưa xác định được vùng lá."),
            AnalysisResult("Blight", .8, last_mask),
        ]) as analyze:
            at.button(key="analyze").click().run()
        self.assertEqual([call.args[0].name for call in analyze.call_args_list],
                         ["leaf.png", "no-leaf.png", "leaf.jpg"])
        self.assertEqual(at.metric[0].value, DISPLAY_NAMES["Common_Rust"])
        self.assertTrue(at.button(key="previous_image").disabled)
        self.assertFalse(at.button(key="next_image").disabled)
        first, failed, last = at.session_state["batch"]
        self.assertIsNone(failed.result)
        self.assertNotEqual(first.result.output_png, last.result.output_png)

        import streamlit as st
        with patch("inference.analyze") as analyze, patch("streamlit.download_button", wraps=st.download_button) as download:
            at.button(key="next_image").click().run()
            self.assertEqual(at.selectbox[0].value, 1)
            self.assertEqual(len(at.metric), 0)
            notice = next(item.proto.body for item in at.get("html") if 'class="leaf-gate-notice"' in item.proto.body)
            self.assertIn("Chưa xác định được lá ngô trong ảnh", notice)
            self.assertFalse(any("Chưa xác định được vùng lá" in error.value for error in at.error))
            buttons = {call.args[0]: call for call in download.call_args_list}
            self.assertNotIn("Tải ảnh hiện tại (PNG)", buttons)
            self.assertEqual(at.multiselect[0].options, ["1. leaf.png", "3. leaf.jpg"])
            self.assertTrue(buttons["Tải ảnh đã chọn (ZIP)"].kwargs["disabled"])
            with ZipFile(BytesIO(buttons["Tải tất cả (ZIP)"].args[1])) as archive:
                self.assertEqual(archive.namelist(), ["01-leaf-ket-qua.png", "03-leaf-ket-qua.png"])
                self.assertEqual(archive.read("01-leaf-ket-qua.png"), first.result.output_png)
                self.assertEqual(archive.read("03-leaf-ket-qua.png"), last.result.output_png)

            at.multiselect[0].set_value([0]).run()
            selected = download.call_args
            self.assertEqual(selected.args[0], "Tải ảnh đã chọn (ZIP)")
            self.assertFalse(selected.kwargs["disabled"])
            with ZipFile(BytesIO(selected.args[1])) as archive:
                self.assertEqual(archive.namelist(), ["01-leaf-ket-qua.png"])
                self.assertEqual(archive.read("01-leaf-ket-qua.png"), first.result.output_png)

            at.button(key="next_image").click().run()
            self.assertEqual(at.selectbox[0].value, 2)
            self.assertTrue(at.button(key="next_image").disabled)
            self.assertEqual(at.metric[0].value, DISPLAY_NAMES["Blight"])
            self.assertEqual(at.multiselect[0].value, [0])
            current = next(call for call in download.call_args_list if call.args[0] == "Tải ảnh hiện tại (PNG)")
            self.assertEqual(current.args[1], last.result.output_png)
            self.assertEqual(current.kwargs["file_name"], "leaf-ket-qua.png")
            self.assertEqual(current.kwargs["on_click"], "ignore")

            at.button(key="previous_image").click().run()
            self.assertEqual(at.selectbox[0].value, 1)
            at.selectbox[0].set_value(0).run()
            self.assertEqual(at.metric[0].value, DISPLAY_NAMES["Common_Rust"])
            self.assertTrue(at.button(key="previous_image").disabled)
            analyze.assert_not_called()


if __name__ == "__main__":
    unittest.main()
