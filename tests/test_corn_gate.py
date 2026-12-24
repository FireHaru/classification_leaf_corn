import unittest
from io import BytesIO
from unittest.mock import patch

import numpy as np
from PIL import Image

import inference


def image_file():
    buffer = BytesIO()
    Image.fromarray(np.full((40, 60, 3), 120, dtype=np.uint8)).save(buffer, format="PNG")
    buffer.seek(0)
    return buffer


class CornGateTests(unittest.TestCase):
    def test_unconfirmed_image_stops_before_disease_models(self):
        for state, label in (("not_corn", "Non_Corn"), ("unsure", "Unsure")):
            with self.subTest(state=state),                     patch.object(inference, "check_corn_leaf", return_value=(state, 0.3)),                     patch.object(inference.cls_model, "forward", side_effect=AssertionError("Bước 1 đã chạy")),                     patch.object(inference.seg_model, "forward", side_effect=AssertionError("Bước 2 đã chạy")):
                result = inference.predict_corn_leaf(image_file())

                self.assertEqual(result["pred_label"], label)
                self.assertIsNone(result["pred_conf_pct"])
                self.assertEqual(result["active_diseases"], [])
                self.assertFalse(result["main_leaf_mask"].any() or result["lesion_mask"].any())
                inference.render_pipeline_overlay(result)

    def test_thresholds_give_three_states(self):
        accept, reject = inference.gate_ckpt["accept"], inference.gate_ckpt["reject"]
        for prob, state in ((accept + 0.01, "corn"), (reject + 0.01, "unsure"), (reject - 0.01, "not_corn")):
            logit = inference.torch.logit(inference.torch.tensor([[prob]]))
            with self.subTest(prob=prob), patch.object(inference.gate_model, "forward", return_value=logit):
                self.assertEqual(inference.check_corn_leaf(Image.new("RGB", (30, 20)))[0], state)


if __name__ == "__main__":
    unittest.main()
