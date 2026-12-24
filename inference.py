import os
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import scipy.ndimage as ndi
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont, ImageOps
from torchvision import models, transforms
from torchvision.transforms import functional as TF

ROOT = Path.cwd()
HANDOFF_DIR = ROOT / "Ban_Giao_Du_Lieu_Cuong_2026_11_21"
CKPT_DIR = ROOT / "outputs" / "checkpoints"
PRED_DIR = ROOT / "outputs" / "predictions"
PRED_DIR.mkdir(parents=True, exist_ok=True)

CLASSES = ("Healthy", "Common_Rust", "Gray_Leaf_Spot", "Blight")
CLASS_VI = {
    "Healthy": "Lá khỏe (Healthy)",
    "Common_Rust": "Bệnh gỉ sắt (Common Rust)",
    "Gray_Leaf_Spot": "Bệnh đốm lá xám (Gray Leaf Spot)",
    "Blight": "Bệnh cháy lá (Blight)",
}
CLS_SIZE, SEG_SIZE = 224, 512
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = DEVICE.type == "cuda"

# Kiểm tra đúng checkpoint 5 lớp (tránh giữ nhầm model 3 lớp từ kernel cũ)
need_load_seg = ("seg_model" not in globals()) or (getattr(getattr(globals().get("seg_model"), "head", None), "out_channels", 0) != 5)
if "cls_model" not in globals() or need_load_seg:
    def _build_cls():
        m = models.efficientnet_b0(weights=None)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, len(CLASSES))
        return m

    class _ConvBlock(nn.Module):
        def __init__(self, ic, oc):
            super().__init__()
            self.block = nn.Sequential(
                nn.Conv2d(ic, oc, 3, padding=1, bias=False), nn.BatchNorm2d(oc), nn.ReLU(inplace=True),
                nn.Conv2d(oc, oc, 3, padding=1, bias=False), nn.BatchNorm2d(oc), nn.ReLU(inplace=True),
            )
        def forward(self, x): return self.block(x)

    class _UpBlock(nn.Module):
        def __init__(self, ic, sc, oc):
            super().__init__()
            self.conv = _ConvBlock(ic + sc, oc)
        def forward(self, x, skip=None):
            x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
            if skip is not None:
                if x.shape[-2:] != skip.shape[-2:]:
                    x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
                x = torch.cat([x, skip], dim=1)
            return self.conv(x)

    class _ResNet34UNet(nn.Module):
        def __init__(self, num_classes=5):
            super().__init__()
            b = models.resnet34(weights=None)
            self.stem = nn.Sequential(b.conv1, b.bn1, b.relu)
            self.maxpool, self.enc1, self.enc2, self.enc3, self.enc4 = b.maxpool, b.layer1, b.layer2, b.layer3, b.layer4
            self.up4, self.up3, self.up2, self.up1, self.up0 = _UpBlock(512,256,256), _UpBlock(256,128,128), _UpBlock(128,64,64), _UpBlock(64,64,48), _UpBlock(48,0,32)
            self.head = nn.Conv2d(32, num_classes, 1)
        def forward(self, x):
            s1 = self.stem(x); s2 = self.enc1(self.maxpool(s1)); s3 = self.enc2(s2); s4 = self.enc3(s3); b = self.enc4(s4)
            return self.head(self.up0(self.up1(self.up2(self.up3(self.up4(b, s4), s3), s2), s1)))

    cls_model = _build_cls().to(DEVICE)
    cls_model.load_state_dict(torch.load(CKPT_DIR / "step1_classifier_effnet_b0.pt", map_location=DEVICE, weights_only=False)["model"])
    cls_model.eval()

    seg_model = _ResNet34UNet(5).to(DEVICE)
    seg_model.load_state_dict(torch.load(CKPT_DIR / "step23_multidisease_resnet34_unet_512.pt", map_location=DEVICE, weights_only=False)["model"])
    seg_model.eval()
    print("Đã nạp checkpoint Đa bệnh (Bước 1 & Bước 2-3 5 lớp) thành công!")

SEG_CLASSES = ("Background", "Healthy_Leaf", "Common_Rust", "Gray_Leaf_Spot", "Blight")
DISEASE_CLASSES = ("Common_Rust", "Gray_Leaf_Spot", "Blight")
DISEASE_TO_SEG = {"Common_Rust": 2, "Gray_Leaf_Spot": 3, "Blight": 4}
MIN_LEAF_COVERAGE = 0.035
DISEASE_COLORS = {
    "Common_Rust": (255, 110, 20),      # Cam sáng
    "Gray_Leaf_Spot": (255, 210, 0),    # Vàng hổ phách
    "Blight": (255, 45, 115),           # Hồng đỏ
}
DISEASE_SHORT_VI = {
    "Common_Rust": "Gỉ sắt (Common Rust)",
    "Gray_Leaf_Spot": "Đốm lá xám (GLS)",
    "Blight": "Cháy lá (Blight)",
}

def load_vn_font(size=18):
    for fp in ("C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/segoeui.ttf"):
        if os.path.exists(fp):
            return ImageFont.truetype(fp, size=size)
    return ImageFont.load_default(size=size)

def filter_main_leaves(
    rgb_np,
    probs_hwc,
    leaf_thresh=0.50,
    focus_prob_thresh=0.75,
    local_blur_ratio=0.28,
    min_area_ratio=0.008,
    min_rel_area=0.04,
    multi_leaf_min_rel_area=0.08,
    multi_leaf_min_area_ratio=0.025,
    min_sharpness_ratio=0.35,
    min_mean_leaf_prob=0.70,
):
    h, w = rgb_np.shape[:2]
    total_px = h * w
    # Hỗ trợ cả model 3 lớp và model 5 lớp
    leaf_prob = probs_hwc[:, :, 1:].sum(axis=2)

    gray = (0.299 * rgb_np[:, :, 0] + 0.587 * rgb_np[:, :, 1] + 0.114 * rgb_np[:, :, 2]) / 255.0
    scale = min(1.0, 512.0 / max(h, w))
    if scale < 0.99:
        sh, sw = max(64, int(round(h * scale))), max(64, int(round(w * scale)))
        gray_s = np.asarray(Image.fromarray((gray * 255).astype(np.uint8)).resize((sw, sh), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
        lp_s = np.asarray(Image.fromarray((np.clip(leaf_prob, 0, 1) * 255).astype(np.uint8)).resize((sw, sh), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    else:
        sh, sw = h, w
        gray_s = gray.astype(np.float32)
        lp_s = leaf_prob.astype(np.float32)
    total_s = sh * sw

    lap_s = np.abs(ndi.laplace(gray_s))
    win = max(7, int(round(0.03 * min(sh, sw))))
    if win % 2 == 0:
        win += 1
    local_lap_s = ndi.uniform_filter(lap_s, size=win)

    # Nếu lá cận cảnh phủ >= 88% khung hình với độ tin cậy cao (>= 0.88), không cắt theo độ nét để giữ nguyên vùng cháy nắng/bệnh sáng màu
    is_full_closeup = float((lp_s >= 0.88).mean()) >= 0.88
    high_conf_s = lp_s >= 0.85
    if high_conf_s.sum() < 50:
        high_conf_s = lp_s >= 0.50
    if is_full_closeup or not high_conf_s.any():
        focus_ok_s = np.ones_like(lp_s, dtype=bool)
    else:
        ref_focus = float(np.percentile(local_lap_s[high_conf_s], 85))
        focus_ok_s = (local_lap_s >= (local_blur_ratio * ref_focus)) | (lp_s >= 0.995)

    raw_s = lp_s >= leaf_thresh
    sharp_cand_s = (lp_s >= focus_prob_thresh) & focus_ok_s

    k_open = max(5, int(round(min(sh, sw) * 0.024)))
    if k_open % 2 == 0:
        k_open += 1
    struct_open = np.ones((k_open, k_open), dtype=bool)
    core_s = ndi.binary_opening(sharp_cand_s, structure=struct_open, iterations=1)
    core_s = ndi.binary_fill_holes(core_s)

    struct = np.ones((3, 3), dtype=bool)
    labeled_s, num_comp = ndi.label(core_s, structure=struct)
    if num_comp == 0:
        core_s = ndi.binary_fill_holes(ndi.binary_opening(raw_s, structure=struct, iterations=1))
        labeled_s, num_comp = ndi.label(core_s, structure=struct)
        if num_comp == 0:
            return np.zeros((h, w), dtype=bool), [], []

    grad_energy_s = ndi.sobel(gray_s, axis=1) ** 2 + ndi.sobel(gray_s, axis=0) ** 2
    areas_s = ndi.sum(np.ones_like(labeled_s, dtype=np.int64), labeled_s, index=range(1, num_comp + 1))
    max_area_s = float(max(areas_s)) if len(areas_s) > 0 else 1.0

    candidates = []
    for cid in range(1, num_comp + 1):
        area_s = int(areas_s[cid - 1])
        comp_s = labeled_s == cid
        candidates.append({
            "cid": cid,
            "area": int(round(area_s / (scale * scale))),
            "area_s": area_s,
            "area_ratio": area_s / total_s,
            "rel_area": area_s / max_area_s,
            "mean_prob": float(lp_s[comp_s].mean()),
            "sharpness": float(np.percentile(grad_energy_s[comp_s], 90)) if comp_s.any() else 0.0,
        })

    valid_cands = [
        c for c in candidates
        if c["area_ratio"] >= min_area_ratio
        and c["rel_area"] >= min_rel_area
        and c["mean_prob"] >= min_mean_leaf_prob
    ]
    if not valid_cands:
        return np.zeros((h, w), dtype=bool), [], []

    max_sharp = max(c["sharpness"] for c in valid_cands) + 1e-8
    primary = max(valid_cands, key=lambda c: c["area_s"] * (c["sharpness"] + 1e-4))

    main_s = np.zeros((sh, sw), dtype=bool)
    kept = []
    for c in candidates:
        c["sharpness_ratio"] = c["sharpness"] / max_sharp
        if c["cid"] == primary["cid"]:
            c["status"] = "kept_primary"
            kept.append(c)
            main_s |= (labeled_s == c["cid"])
        elif (
            c["area_ratio"] >= min_area_ratio
            and c["rel_area"] >= min_rel_area
            and c["sharpness_ratio"] >= min_sharpness_ratio
            and c["mean_prob"] >= min_mean_leaf_prob
            and (c["rel_area"] >= multi_leaf_min_rel_area or c["area_ratio"] >= multi_leaf_min_area_ratio)
        ):
            c["status"] = "kept_secondary_leaf"
            kept.append(c)
            main_s |= (labeled_s == c["cid"])

    # Khôi phục mép lá và chóp lá sắc nét vừa đủ phần bị co khi mở (tránh vươn ra lá mờ sát viền)
    k_rest = max(3, k_open // 2 + 2)
    if k_rest % 2 == 0:
        k_rest += 1
    struct_rest = np.ones((k_rest, k_rest), dtype=bool)
    dil_s = ndi.binary_dilation(main_s, structure=struct_rest, iterations=1)
    main_s = main_s | (dil_s & raw_s & focus_ok_s)
    # Lấp các hõm bóng râm xanh lõm vào giữa hai lá giao nhau (chỉ nhận pixel có xác suất >= 0.28 hoặc sắc xanh lá rõ)
    k_close = max(5, int(round(min(sh, sw) * 0.018)))
    if k_close % 2 == 0:
        k_close += 1
    closed_s = ndi.binary_closing(main_s, structure=np.ones((k_close, k_close), dtype=bool))
    rgb_s = np.asarray(Image.fromarray(rgb_np).resize((sw, sh), Image.Resampling.BILINEAR), dtype=np.int16)
    green_leaf_s = ((rgb_s[:, :, 1] - rgb_s[:, :, 0]) >= 14) & ((rgb_s[:, :, 1] - rgb_s[:, :, 2]) >= 8)
    main_s = main_s | (closed_s & ~main_s & ((lp_s >= 0.28) | green_leaf_s) & focus_ok_s)
    main_s = ndi.binary_fill_holes(main_s)

    removed_s = raw_s & ~main_s
    rem_cc, n_rem = ndi.label(removed_s, structure=struct)
    rejected = []
    if n_rem > 0:
        rem_areas = ndi.sum(np.ones_like(rem_cc, dtype=np.int64), rem_cc, index=range(1, n_rem + 1))
        min_rem_s = max(12, int(0.002 * total_s))
        for rid, r_area in enumerate(rem_areas, start=1):
            if r_area >= min_rem_s:
                rejected.append({"cid": rid, "area": int(round(r_area / (scale * scale))), "status": "rejected_blurry_or_bg"})

    if scale < 0.99:
        main_leaf_mask = (np.asarray(Image.fromarray(main_s.astype(np.uint8) * 255).resize((w, h), Image.Resampling.BILINEAR)) >= 128) & (leaf_prob >= leaf_thresh)
    else:
        main_leaf_mask = main_s

    fin_cc, n_fin = ndi.label(main_leaf_mask, structure=struct)
    if n_fin:
        min_fin_px = max(32, int(min_area_ratio * total_px))
        keep_fin = np.bincount(fin_cc.ravel()) >= min_fin_px
        keep_fin[0] = False
        main_leaf_mask = keep_fin[fin_cc]

    if main_leaf_mask.mean() < MIN_LEAF_COVERAGE:
        main_leaf_mask.fill(False)
        kept = []

    return main_leaf_mask, kept, rejected


def _extract_disease_zones(mask_bool, disease_prob_hw, main_leaf_px, h, w):
    # Gom các đốm cùng bệnh ở gần nhau để khoanh vùng rõ ràng, tránh hàng trăm khung chồng chéo
    if not mask_bool.any():
        return []
    k_close = max(5, int(round(min(h, w) * 0.030)))
    if k_close % 2 == 0:
        k_close += 1
    scale = min(1.0, 512.0 / max(h, w))
    if scale < 0.99:
        sh, sw = max(64, int(round(h * scale))), max(64, int(round(w * scale)))
        m_s = np.asarray(Image.fromarray(mask_bool.astype(np.uint8) * 255).resize((sw, sh), Image.Resampling.NEAREST)) > 0
        k_s = max(3, int(round(k_close * scale)))
        if k_s % 2 == 0:
            k_s += 1
        closed_s = ndi.binary_closing(m_s, structure=np.ones((k_s, k_s), dtype=bool))
        closed = np.asarray(Image.fromarray(closed_s.astype(np.uint8) * 255).resize((w, h), Image.Resampling.NEAREST)) > 0
    else:
        closed = ndi.binary_closing(mask_bool, structure=np.ones((k_close, k_close), dtype=bool))

    cc, n_cc = ndi.label(closed, structure=np.ones((3, 3), dtype=bool))
    zones = []
    if n_cc == 0:
        return zones

    slices = ndi.find_objects(cc)
    for zid, sl in enumerate(slices, start=1):
        if sl is None:
            continue
        sub_m = (cc[sl] == zid) & mask_bool[sl]
        px = int(sub_m.sum())
        if px == 0:
            continue
        pct = 100.0 * px / max(main_leaf_px, 1)
        conf = float(disease_prob_hw[sl][sub_m].mean()) * 100.0
        y1, y2 = sl[0].start, sl[0].stop
        x1, x2 = sl[1].start, sl[1].stop
        zones.append({"bbox": (x1, y1, x2, y2), "px": px, "area_pct": pct, "conf_pct": conf})

    zones.sort(key=lambda z: z["px"], reverse=True)
    # Giữ vùng lớn nhất và các vùng có ý nghĩa (>= 0.8% diện tích lá chính, tối đa 3 khung/bệnh)
    kept_zones = [z for i, z in enumerate(zones) if i == 0 or (z["area_pct"] >= 0.35 and i < 4)]
    return kept_zones


# --- BƯỚC 0: Xác nhận ảnh là lá ngô, chạy trước Bước 1 ---
if "gate_model" not in globals():
    gate_ckpt = torch.load(CKPT_DIR / "step0_corn_gate_effnet_b0_v2.pt", map_location=DEVICE, weights_only=True)
    gate_model = models.efficientnet_b0(weights=None)
    gate_model.classifier[1] = nn.Linear(gate_model.classifier[1].in_features, 1)
    gate_model.load_state_dict(gate_ckpt["model"])
    gate_model.to(DEVICE).eval()

GATE_VI = {
    "corn": "Lá ngô",
    "unsure": "Không chắc là lá ngô, hãy chụp lại",
    "not_corn": "Không phải lá ngô",
}


def check_corn_leaf(img):
    """Trả về trạng thái ("corn", "unsure", "not_corn") và xác suất ảnh là lá ngô."""
    # Hai lần resize giống hệt lúc train (train_gate.py)
    for size in (gate_ckpt["cache_size"], gate_ckpt["input_size"]):
        img = img.resize((size, size), Image.Resampling.BILINEAR)
    x = TF.normalize(TF.to_tensor(img), IMAGENET_MEAN, IMAGENET_STD).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        prob = torch.sigmoid(gate_model(x)).item()
    if prob >= gate_ckpt["accept"]:
        return "corn", prob
    return ("not_corn" if prob < gate_ckpt["reject"] else "unsure"), prob


def predict_corn_leaf(image_path, use_tta=True):
    cls_model.eval()
    seg_model.eval()

    with Image.open(image_path) as im:
        orig_img = im.convert("RGB")
        gate_state, gate_prob = check_corn_leaf(ImageOps.exif_transpose(im).convert("RGB"))
    orig_w, orig_h = orig_img.size
    rgb_np = np.asarray(orig_img, dtype=np.uint8)

    # --- BƯỚC 0: Không phải hoặc không chắc là lá ngô thì dừng, không phân loại bệnh, không tô mask ---
    if gate_state != "corn":
        empty = np.zeros((orig_h, orig_w), dtype=bool)
        return {
            "image_path": str(image_path),
            "orig_rgb": rgb_np,
            "gate_state": gate_state,
            "gate_prob_pct": gate_prob * 100.0,
            "pred_label": "Unsure" if gate_state == "unsure" else "Non_Corn",
            "pred_label_vi": GATE_VI[gate_state],
            "pred_conf_pct": None,
            "active_diseases": [],
            "cls_probs": None,
            "disease_stats": {},
            "disease_masks": {},
            "disease_zones": {},
            "raw_leaf_mask": empty,
            "main_leaf_mask": empty,
            "lesion_mask": empty,
            "lesion_pct": 0.0,
            "num_main_leaves": 0,
            "per_leaf_stats": [],
            "kept_leaves": [],
            "rejected_regions": [],
        }

    # --- BƯỚC 1: Phân loại tổng thể 4 nhóm ---
    cls_tf = transforms.Compose([
        transforms.Resize((CLS_SIZE, CLS_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    x_cls = cls_tf(orig_img).unsqueeze(0).to(DEVICE)
    with torch.no_grad(), torch.amp.autocast("cuda", enabled=USE_AMP):
        cls_probs = F.softmax(cls_model(x_cls), dim=1)[0].float().cpu().numpy()
    cls_probs_dict = {c: float(p) * 100.0 for c, p in zip(CLASSES, cls_probs)}

    # --- BƯỚC 2: Phân đoạn 5 lớp + lọc lá chính (nhiều lá, loại nền & lá mờ) ---
    seg_img = orig_img.resize((SEG_SIZE, SEG_SIZE), Image.Resampling.BILINEAR)
    x_seg = TF.normalize(TF.to_tensor(seg_img), IMAGENET_MEAN, IMAGENET_STD).unsqueeze(0).to(DEVICE)
    with torch.no_grad(), torch.amp.autocast("cuda", enabled=USE_AMP):
        seg_probs = F.softmax(seg_model(x_seg), dim=1)
        if use_tta:
            seg_probs_flip = F.softmax(seg_model(torch.flip(x_seg, dims=[3])), dim=1)
            seg_probs = 0.5 * (seg_probs + torch.flip(seg_probs_flip, dims=[3]))

    probs_orig = F.interpolate(seg_probs.float(), size=(orig_h, orig_w), mode="bilinear", align_corners=False)
    probs_hwc = probs_orig[0].permute(1, 2, 0).cpu().numpy()

    main_leaf_mask, kept_leaves, rejected_regions = filter_main_leaves(rgb_np, probs_hwc)
    raw_seg_cls = probs_hwc.argmax(axis=2)
    main_leaf_px = int(main_leaf_mask.sum())

    # --- BƯỚC 3: Tách từng loại bệnh, tính xác suất đa bệnh & khoanh vùng riêng ---
    disease_masks = {}
    disease_stats = {}
    disease_zones = {}
    min_disease_px = max(16, int(0.0005 * max(main_leaf_px, 1)))
    struct = np.ones((3, 3), dtype=bool)

    for d_name in DISEASE_CLASSES:
        cid = DISEASE_TO_SEG[d_name]
        d_mask = (raw_seg_cls == cid) & main_leaf_mask
        # Lọc các chấm đơn lẻ nhiễu quá nhỏ
        cc, n_cc = ndi.label(d_mask, structure=struct)
        if n_cc > 0:
            areas = ndi.sum(np.ones_like(cc, dtype=np.int64), cc, index=range(1, n_cc + 1))
            min_blob = max(4, int(0.00015 * max(main_leaf_px, 1)))
            keep_ids = [i + 1 for i, a in enumerate(areas) if a >= min_blob]
            d_mask = np.isin(cc, keep_ids) if keep_ids else np.zeros_like(d_mask)

        d_px = int(d_mask.sum())
        d_area_pct = (100.0 * d_px / main_leaf_px) if main_leaf_px > 0 else 0.0

        # Tính xác suất hiện diện của bệnh d trên lá (kết hợp bằng chứng pixel + Bước 1)
        d_prob_map = probs_hwc[:, :, cid]
        if d_px > 0:
            mean_seg_conf = float(d_prob_map[d_mask].mean()) * 100.0
        elif main_leaf_px > 0:
            mean_seg_conf = float(np.percentile(d_prob_map[main_leaf_mask], 98)) * 100.0
        else:
            mean_seg_conf = 0.0

        # Trọng số dung hòa Bước 1 và bằng chứng phân đoạn từng vùng
        coverage_factor = min(1.0, d_area_pct / 2.5) if d_area_pct > 0 else 0.0
        seg_evidence = mean_seg_conf * (0.35 + 0.65 * coverage_factor) if d_px >= min_disease_px else mean_seg_conf * 0.25
        multi_prob = min(99.9, 0.30 * cls_probs_dict[d_name] + 0.70 * seg_evidence)
        if d_px >= min_disease_px and d_area_pct >= 0.45:
            multi_prob = max(multi_prob, min(99.5, 0.20 * cls_probs_dict[d_name] + 0.80 * mean_seg_conf))

        is_present = (d_px >= min_disease_px and d_area_pct >= 0.50 and mean_seg_conf >= 35.0)
        disease_masks[d_name] = d_mask
        disease_stats[d_name] = {
            "px": d_px,
            "area_pct": d_area_pct,
            "seg_conf_pct": mean_seg_conf,
            "cls_prob_pct": cls_probs_dict[d_name],
            "multi_prob_pct": multi_prob,
            "present": is_present,
        }
        disease_zones[d_name] = _extract_disease_zones(d_mask, d_prob_map, main_leaf_px, orig_h, orig_w) if is_present else []

    active_diseases = [d for d in DISEASE_CLASSES if disease_stats[d]["present"]]
    active_diseases.sort(key=lambda d: disease_stats[d]["area_pct"], reverse=True)

    lesion_mask = np.zeros_like(main_leaf_mask)
    for d in DISEASE_CLASSES:
        lesion_mask |= disease_masks[d]
    lesion_px = int(lesion_mask.sum())
    lesion_pct = (100.0 * lesion_px / main_leaf_px) if main_leaf_px > 0 else 0.0

    if main_leaf_px == 0:
        pred_label = "Non_Leaf"
        pred_label_vi = "Không phát hiện lá ngô"
        pred_conf_pct = None
    elif not active_diseases:
        pred_label = "Healthy"
        pred_label_vi = CLASS_VI["Healthy"]
        pred_conf_pct = max(cls_probs_dict["Healthy"], 100.0 - max(disease_stats[d]["multi_prob_pct"] for d in DISEASE_CLASSES))
    else:
        pred_label = active_diseases[0]
        pred_label_vi = " + ".join(DISEASE_SHORT_VI[d] for d in active_diseases)
        pred_conf_pct = max(disease_stats[d]["multi_prob_pct"] for d in active_diseases)

    labeled_kept, n_kept = ndi.label(main_leaf_mask, structure=struct)
    per_leaf_stats = []
    for lid in range(1, n_kept + 1):
        l_mask = labeled_kept == lid
        l_px = int(l_mask.sum())
        d_px = int((lesion_mask & l_mask).sum())
        per_leaf_stats.append({
            "leaf_id": lid,
            "leaf_px": l_px,
            "lesion_px": d_px,
            "lesion_pct": (100.0 * d_px / l_px) if l_px > 0 else 0.0,
        })

    return {
        "image_path": str(image_path),
        "orig_rgb": rgb_np,
        "gate_state": gate_state,
        "gate_prob_pct": gate_prob * 100.0,
        "pred_label": pred_label,
        "pred_label_vi": pred_label_vi,
        "pred_conf_pct": pred_conf_pct,
        "active_diseases": active_diseases,
        "cls_probs": cls_probs_dict,
        "disease_stats": disease_stats,
        "disease_masks": disease_masks,
        "disease_zones": disease_zones,
        "raw_leaf_mask": (raw_seg_cls > 0),
        "main_leaf_mask": main_leaf_mask,
        "lesion_mask": lesion_mask,
        "lesion_pct": lesion_pct,
        "num_main_leaves": n_kept,
        "per_leaf_stats": per_leaf_stats,
        "kept_leaves": kept_leaves,
        "rejected_regions": rejected_regions,
    }


def render_pipeline_overlay(res):
    if res["gate_state"] != "corn":
        img = Image.fromarray(res["orig_rgb"])
        if img.width < 900:
            img = img.resize((900, round(img.height * 900 / img.width)), Image.Resampling.BILINEAR)
        scale = img.width / 900
        canvas = Image.new("RGB", (img.width, img.height + round(50 * scale)), (18, 22, 28))
        canvas.paste(img, (0, round(50 * scale)))
        text = f"Bước 0: {res['pred_label_vi']}  |  Xác suất là lá ngô: {res['gate_prob_pct']:.1f}%"
        ImageDraw.Draw(canvas).text((16 * scale, 12 * scale), text, fill=(255, 220, 110), font=load_vn_font(round(20 * scale)))
        return canvas

    rgb = res["orig_rgb"].astype(np.float32).copy()
    h, w = rgb.shape[:2]
    leaf_m = res["main_leaf_mask"]
    lesion_m = res["lesion_mask"]
    healthy_m = leaf_m & ~lesion_m

    overlay = rgb.copy()
    overlay[~leaf_m] = overlay[~leaf_m] * 0.35 + np.array([15, 18, 22], dtype=np.float32) * 0.65
    overlay[healthy_m] = overlay[healthy_m] * 0.74 + np.array([40, 205, 105], dtype=np.float32) * 0.26

    # Tô màu riêng từng loại bệnh trên các vùng tổn thương
    for d_name in DISEASE_CLASSES:
        d_m = res["disease_masks"][d_name]
        if d_m.any():
            col = np.array(DISEASE_COLORS[d_name], dtype=np.float32)
            overlay[d_m] = overlay[d_m] * 0.38 + col * 0.62

    # Vẽ viền lá chính màu xanh ngọc
    eroded = ndi.binary_erosion(leaf_m, structure=np.ones((3, 3), dtype=bool), iterations=max(1, min(h, w) // 180))
    overlay[leaf_m & ~eroded] = np.array([0, 255, 170], dtype=np.float32)

    vis_img = Image.fromarray(np.clip(overlay, 0, 255).astype(np.uint8))
    scale_r = 1.0
    if w < 900:
        scale_r = 900.0 / w
        vis_img = vis_img.resize((900, int(round(h * scale_r))), Image.Resampling.BILINEAR)

    f_scale = max(1.0, vis_img.width / 880.0)
    banner_h = int(round(118 * f_scale))
    canvas = Image.new("RGB", (vis_img.width, vis_img.height + banner_h), (18, 22, 28))
    canvas.paste(vis_img, (0, banner_h))
    draw = ImageDraw.Draw(canvas)

    font_big = load_vn_font(int(round(20 * f_scale)))
    font_med = load_vn_font(int(round(14 * f_scale)))
    font_tag = load_vn_font(int(round(14 * f_scale)))

    # Khoanh vùng & gắn nhãn tên từng loại bệnh trực tiếp trên ảnh
    placed_boxes = []
    line_w = max(2, int(round(2.5 * f_scale)))
    for d_name in res["active_diseases"]:
        col = DISEASE_COLORS[d_name]
        st = res["disease_stats"][d_name]
        for z in res["disease_zones"][d_name]:
            x1, y1, x2, y2 = [int(round(v * scale_r)) for v in z["bbox"]]
            y1_c, y2_c = y1 + banner_h, y2 + banner_h
            draw.rectangle([x1, y1_c, x2, y2_c], outline=col, width=line_w)

            tag_txt = f"{DISEASE_SHORT_VI[d_name]}: XS {st['multi_prob_pct']:.0f}% | {z['area_pct']:.1f}%"
            tb = draw.textbbox((0, 0), tag_txt, font=font_tag)
            tw, th = tb[2] - tb[0], tb[3] - tb[1]
            pad_t = int(round(4 * f_scale))

            tx = max(4, min(x1, vis_img.width - tw - 2 * pad_t - 4))
            ty = max(banner_h + 4, y1_c - th - 2 * pad_t - 2)
            # Tránh đè nhãn lên nhãn đã vẽ trước đó
            for px1, py1, px2, py2 in placed_boxes:
                if not (tx + tw + 2 * pad_t < px1 or tx > px2 or ty + th + 2 * pad_t < py1 or ty > py2):
                    ty = min(canvas.height - th - 2 * pad_t - 4, py2 + 3)

            tag_rect = (tx, ty, tx + tw + 2 * pad_t, ty + th + 2 * pad_t)
            placed_boxes.append(tag_rect)
            draw.rectangle(tag_rect, fill=(16, 20, 26), outline=col, width=max(1, line_w - 1))
            draw.text((tx + pad_t, ty + pad_t - 1), tag_txt, fill=col, font=font_tag)

    # Banner tóm tắt phía trên: Kết luận + Xác suất tất cả các loại bệnh
    px_x = int(round(16 * f_scale))
    if res["pred_label"] == "Non_Leaf":
        title = res["pred_label_vi"]
        t_col = (180, 190, 205)
    elif not res["active_diseases"]:
        title = f"Kết luận: Lá khỏe (Healthy)  |  Độ tin cậy: {res['pred_conf_pct']:.1f}%"
        t_col = (110, 245, 155)
    elif len(res["active_diseases"]) == 1:
        title = f"Kết luận: {res['pred_label_vi']}  |  Xác suất: {res['pred_conf_pct']:.1f}%"
        t_col = DISEASE_COLORS[res["active_diseases"][0]]
    else:
        title = f"Phát hiện {len(res['active_diseases'])} bệnh cùng lúc: {res['pred_label_vi']}"
        t_col = (255, 220, 110)

    draw.text((px_x, int(round(10 * f_scale))), title, fill=t_col, font=font_big)

    # Dòng 2: Xác suất & diện tích từng bệnh (có ô màu chú giải tương ứng vùng khoanh)
    cur_x = px_x
    y_row2 = int(round(44 * f_scale))
    box_s = int(round(12 * f_scale))
    for d_name in DISEASE_CLASSES:
        st = res["disease_stats"][d_name]
        col = DISEASE_COLORS[d_name]
        draw.rectangle([cur_x, y_row2 + 2, cur_x + box_s, y_row2 + 2 + box_s], fill=col)
        cur_x += box_s + int(round(6 * f_scale))
        seg_txt = f"{d_name}: XS {st['multi_prob_pct']:.1f}% (DT {st['area_pct']:.1f}%)   "
        draw.text((cur_x, y_row2), seg_txt, fill=(240, 244, 248) if st["present"] else (155, 165, 178), font=font_med)
        tb = draw.textbbox((0, 0), seg_txt, font=font_med)
        cur_x += tb[2] - tb[0]

    # Dòng 3: Xác suất Healthy (Bước 1) + Thống kê Bước 2 & 3
    y_row3 = int(round(78 * f_scale))
    cls_str = f"Bước 1 Softmax: H={res['cls_probs']['Healthy']:.1f}% | Rust={res['cls_probs']['Common_Rust']:.1f}% | GLS={res['cls_probs']['Gray_Leaf_Spot']:.1f}% | Blight={res['cls_probs']['Blight']:.1f}%"
    line3 = f"Tổng bệnh: {res['lesion_pct']:.2f}% lá chính ({res['num_main_leaves']} lá chính, loại {len(res['rejected_regions'])} vùng mờ/nền)  |  {cls_str}"
    draw.text((px_x, y_row3), line3, fill=(200, 210, 222), font=load_vn_font(int(round(13 * f_scale))))
    return canvas
