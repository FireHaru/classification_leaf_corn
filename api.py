from base64 import b64encode
from io import BytesIO

import numpy as np
from fastapi import FastAPI, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

from inference import predict_corn_leaf

app = FastAPI()


@app.post("/predict")
def predict(image: UploadFile):
    try:
        result = predict_corn_leaf(image.file)
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError) as exc:
        raise HTTPException(400, "Không đọc được ảnh tải lên.") from exc

    if result["num_main_leaves"] == 0:
        return {"status": "no_leaf"}

    # Mặt nạ theo quy ước của UI: 0 = nền, 1 = lá, 2 = vùng bệnh.
    mask = np.zeros_like(result["main_leaf_mask"], dtype=np.uint8)
    mask[result["main_leaf_mask"]] = 1
    mask[result["lesion_mask"]] = 2

    with BytesIO() as buffer:
        Image.fromarray(mask).save(buffer, format="PNG")
        mask_png_base64 = b64encode(buffer.getvalue()).decode("ascii")

    return {
        "status": "ok",
        "label": result["pred_label_vi"],
        "disease_label": result["pred_label"],
        "confidence": result["pred_conf_pct"] / 100.0,
        "lesion_pct": result["lesion_pct"],
        "active_diseases": result["active_diseases"],
        "disease_stats": result["disease_stats"],
        "mask_png_base64": mask_png_base64,
    }

fastapi
uvicorn
python-multipart