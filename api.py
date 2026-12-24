from base64 import b64encode
from io import BytesIO

import numpy as np
from fastapi import FastAPI, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

from inference import DISEASE_TO_SEG, predict_corn_leaf

app = FastAPI()


def encode_mask(mask):
    with BytesIO() as buffer:
        Image.fromarray(mask).save(buffer, format="PNG")
        return b64encode(buffer.getvalue()).decode("ascii")


@app.post("/predict")
def predict(image: UploadFile):
    try:
        result = predict_corn_leaf(image.file)
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError) as exc:
        raise HTTPException(400, "Không đọc được ảnh tải lên.") from exc

    if result["gate_state"] != "corn":
        return {"status": result["gate_state"]}
    if result["num_main_leaves"] == 0:
        return {"status": "no_leaf"}

    # Both masks share the frame and leaf boundary of the uploaded image.
    mask = np.zeros_like(result["main_leaf_mask"], dtype=np.uint8)
    mask[result["main_leaf_mask"]] = 1
    active_diseases = result["active_diseases"]
    disease_mask = mask.copy()
    for disease in active_diseases:
        disease_mask[result["disease_masks"][disease]] = DISEASE_TO_SEG[disease]

    mask[result["lesion_mask"]] = 2

    return {
        "status": "ok",
        "label": result["pred_label_vi"] if active_diseases else "Chưa phát hiện bệnh trong nhóm hỗ trợ",
        "disease_label": result["pred_label"],
        "confidence": result["pred_conf_pct"] / 100.0,
        "lesion_pct": result["lesion_pct"],
        "active_diseases": active_diseases,
        "disease_stats": result["disease_stats"],
        "mask_png_base64": encode_mask(mask),
        "disease_mask_png_base64": encode_mask(disease_mask),
    }
