"""Regression tests for truthful, compact Vietnamese results."""
from unittest.mock import patch
import unittest
import numpy as np
from PIL import Image
import test_ui
from inference import AnalysisResult, DISPLAY_NAMES, CLASS_NAMES
from result_views import lesion_overlay


class RevisedFlowTests(unittest.TestCase):
    app = test_ui.AppFlowTests.app
    sample_result = test_ui.AppFlowTests.sample_result
    load_fixture = test_ui.AppFlowTests.load_fixture
    def test_single_page_has_no_removed_copy_and_rerun_preserves_result(self):
        at = self.app()
        self.assertEqual(len(at.radio), 0)
        for text in ("Giải thích thuật toán", "KHÔNG GIAN PHÂN TÍCH ẢNH", "<footer>",
                     "QUAN SÁT CHIẾC LÁ", "KHÁM PHÁ QUA HÌNH ẢNH",
                     "NÔNG NGHIỆP × TRÍ TUỆ NHÂN TẠO", "BẢN TRÌNH DIỄN MÔ PHỎNG",
                     "BẮT ĐẦU TỪ MỘT BỨC ẢNH", 'class="stage-number"',
                     '<span>01</span>', '<span>02</span>'):
            self.assertNotIn(text, " ".join(item.value for item in at.markdown))
        self.sample_result(at)
        with patch("inference.analyze", side_effect=AssertionError("must not run")):
            at.run()
        self.assertEqual(at.metric[0].value, DISPLAY_NAMES["Common_Rust"])
        self.assertEqual(at.session_state["status"], "success")
        self.assertEqual(len(at.warning), 0)
        self.assertTrue(at.session_state["result"].simulated)
        visible_text = " ".join(item.value for item in list(at.markdown) + list(at.caption))
        for phrase in ("mô phỏng", "minh họa", "tổng hợp", "trình diễn", "<footer>"):
            self.assertNotIn(phrase, visible_text.lower())

    def test_sample_button_opens_results_and_upload_clears_them(self):
        at = self.app()
        at.button(key="sample_preview").click().run()
        self.assertEqual(len(at.exception), 0)
        self.assertEqual(at.session_state["status"], "success")
        self.assertTrue(at.session_state["result"].simulated)
        self.assertEqual(at.metric[0].value, DISPLAY_NAMES["Common_Rust"])
        self.assertEqual(len(at.get("image")), 2)
        at.file_uploader[0].upload("own.png", test_ui.png_bytes(), "image/png").run()
        self.assertIsNone(at.session_state["result"])
        self.assertIsNone(at.session_state["source"].sample_class)
        at.button(key="analyze").click().run()
        self.assertEqual(at.session_state["status"], "not_connected")
        self.assertEqual(len(at.metric), 0)
        self.assertEqual(len(at.get("image")), 1)

    def test_missing_mask_does_not_hide_classification_or_invent_area(self):
        at = self.app()
        self.load_fixture(at)
        with patch("inference.analyze", return_value=AnalysisResult("Blight", .9, None, False)):
            at.button(key="analyze").click().run()
        self.assertEqual(len(at.exception), 0)
        self.assertEqual(at.metric[0].value, "Bệnh cháy lá")
        self.assertEqual(at.metric[1].value, "Chưa xác định")
        self.assertEqual(len(at.get("image")), 1)
        self.assertEqual(len(at.warning), 0)

    def test_all_background_is_unknown_area_not_zero_or_healthy(self):
        at = self.app()
        self.load_fixture(at)
        result = AnalysisResult("Blight", .9, np.zeros((480, 640), dtype=np.uint8), True)
        with patch("inference.analyze", return_value=result):
            at.button(key="analyze").click().run()
        self.assertEqual(at.metric[0].value, "Bệnh cháy lá")
        self.assertEqual(at.metric[1].value, "Chưa xác định")
        self.assertEqual(at.session_state["status"], "success")

    def test_invalid_label_confidence_or_probabilities_show_no_prediction(self):
        for result in [AnalysisResult("imaginary", .9, None, True),
                       AnalysisResult("Healthy", float("nan"), None, True),
                       AnalysisResult("Healthy", 1.1, None, True),
                       AnalysisResult("Healthy", .9, None, True, probabilities={"Healthy": .9})]:
            with self.subTest(result=result):
                at = self.app()
                self.load_fixture(at)
                with patch("inference.analyze", return_value=result):
                    at.button(key="analyze").click().run()
                self.assertEqual(len(at.metric), 0)
                self.assertEqual(at.session_state["status"], "error")

    def test_main_result_shows_only_one_class_and_no_chart_table_or_confidence(self):
        at = self.app()
        self.sample_result(at)
        text = " ".join(item.value for item in at.markdown)
        self.assertEqual(len(at.metric), 2)
        for name in set(DISPLAY_NAMES.values()) - {DISPLAY_NAMES["Common_Rust"]}:
            self.assertNotIn(name, text)
        self.assertEqual(len(at.table), 0)
        self.assertEqual(len(at.progress), 0)
        self.assertNotIn("Confidence", text)
        self.assertNotIn("Pixel", text)
        self.assertEqual([button.key for button in at.button if (button.key or "").startswith("sample")], ["sample_preview"])


class LesionOverlayTests(unittest.TestCase):
    def test_only_lesion_pixels_change_and_image_is_not_mutated(self):
        image = Image.new("RGB", (3, 1), (10, 40, 20))
        before = np.asarray(image).copy()
        rendered = np.asarray(lesion_overlay(image, np.array([[0, 1, 2]])))
        np.testing.assert_array_equal(rendered[0, :2], before[0, :2])
        self.assertFalse(np.array_equal(rendered[0, 2], before[0, 2]))
        np.testing.assert_array_equal(np.asarray(image), before)
