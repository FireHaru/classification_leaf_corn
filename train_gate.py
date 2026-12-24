#!/usr/bin/env python3
"""Train và đánh giá mô hình Bước 0: ảnh có phải lá ngô không (EfficientNet-B0, 224x224).

Chạy ở thư mục gốc dự án, sau khi đã có data_gate/manifest.csv:
    python train_gate.py              # train (tự chạy tiếp nếu lần trước bị ngắt) rồi đánh giá
    python train_gate.py --eval-only  # chỉ đánh giá lại, ví dụ sau khi thêm ảnh vào data_gate/my_test
    python train_gate.py --tag v2 --compare outputs/checkpoints/step0_corn_gate_effnet_b0.pt
                                      # train bản mới ra tệp riêng, rồi chấm cả bản cũ trên cùng tập ảnh

Mô hình được lưu riêng, không đụng tới checkpoint của các bước 1-3.
Tập test chỉ dùng để báo cáo; epoch và ngưỡng được chọn trên tập validation.
"""
import argparse
import csv
import hashlib
import json
import math
import random
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import scipy.ndimage as ndi
import torch
import torch.nn as nn
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont, ImageOps
from torchvision import models

SEED = 42
CACHE_SIZE, INPUT_SIZE = 256, 224
MEAN = np.array((0.485, 0.456, 0.406), np.float32)
STD = np.array((0.229, 0.224, 0.225), np.float32)
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
FROZEN_STAGES = 4          # giữ nguyên các tầng đầu của mô hình pretrained: nhanh hơn, ít tốn RAM hơn
TARGET_RECALL = 0.99       # giữ lại ít nhất 99% ảnh lá ngô
MAX_FALSE_ACCEPT = 0.005   # tỷ lệ nhận nhầm mong muốn khi chọn ngưỡng
MIN_BACKGROUND = 0.08      # nền trơn phải chiếm ít nhất 8% ảnh mới được thay...
MAX_BACKGROUND_STD = 32    # ...và có độ sáng tương đối đều


# ---------------------------------------------------------------- ảnh

def load_square(path):
    """Tiền xử lý dùng chung cho train, đánh giá và suy luận: RGB, đúng chiều, 256x256."""
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert("RGB").resize((CACHE_SIZE, CACHE_SIZE), Image.Resampling.BILINEAR)


def to_input(im):
    if im.size != (INPUT_SIZE, INPUT_SIZE):
        im = im.resize((INPUT_SIZE, INPUT_SIZE), Image.Resampling.BILINEAR)
    return ((np.asarray(im, np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1)


def plain_background(rgb):
    """Mặt nạ nền đen hoặc nền xám/trắng trơn nối liền với viền ảnh; None nếu không có."""
    a = rgb.astype(np.int16)
    hi, lo = a.max(2), a.min(2)
    best = None
    not_green = 2 * a[..., 1] - a[..., 0] - a[..., 2] < 10  # lá loá sáng vẫn hơi xanh, nền xám thì không
    for mask in (hi < 24, (hi > 70) & not_green & ((hi - lo) * 255 < 45 * np.maximum(hi, 1))):
        labels, n = ndi.label(ndi.binary_opening(mask, iterations=5))  # bỏ gân lá và vệt loá mảnh
        if not n:
            continue
        edge = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
        connected = ndi.binary_dilation(np.isin(labels, edge[edge > 0]), iterations=5, mask=mask)
        if connected.mean() < MIN_BACKGROUND or a[connected].mean(1).std() > MAX_BACKGROUND_STD:
            continue
        if best is None or connected.sum() > best.sum():
            best = connected
    return best


def replace_background(rgb, new):
    mask = plain_background(rgb)
    if mask is None or mask.mean() > 0.85:
        return None
    alpha = ndi.gaussian_filter(ndi.binary_dilation(mask).astype(np.float32), 0.8)[..., None]
    return (rgb * (1 - alpha) + new * alpha).astype(np.uint8)


def on_canvas(im, scale, color, angle=0.0, offset=(0.5, 0.5)):
    """Thu nhỏ ảnh và đặt lên nền trơn."""
    side = max(8, int(CACHE_SIZE * scale))
    small = im.resize((side, side), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (CACHE_SIZE, CACHE_SIZE), color)
    canvas.paste(small, (int((CACHE_SIZE - side) * offset[0]), int((CACHE_SIZE - side) * offset[1])))
    return canvas.rotate(angle, Image.Resampling.BILINEAR, fillcolor=color) if angle else canvas


def augment(rgb, rng, backgrounds):
    """Cùng một phép biến đổi cho cả hai lớp, để nền ảnh không trở thành dấu hiệu nhận biết."""
    if rng.random() < 0.6:
        if rng.random() < 0.7:
            new = backgrounds(rng)
        else:
            new = np.full_like(rgb, [rng.randrange(256) for _ in range(3)])
        swapped = replace_background(rgb, new)
        rgb = rgb if swapped is None else swapped
    im = Image.fromarray(rgb)
    if rng.random() < 0.3:
        gray = rng.randrange(256)
        color = rng.choice([(0, 0, 0), (gray,) * 3, tuple(rng.randrange(256) for _ in range(3))])
        im = on_canvas(im, rng.uniform(0.5, 0.95), color, rng.uniform(-45, 45), (rng.random(), rng.random()))
    else:
        area, ratio = rng.uniform(0.35, 1.0), math.exp(rng.uniform(-0.29, 0.29))
        w = min(CACHE_SIZE, int(CACHE_SIZE * math.sqrt(area * ratio)))
        h = min(CACHE_SIZE, int(CACHE_SIZE * math.sqrt(area / ratio)))
        x, y = rng.randint(0, CACHE_SIZE - w), rng.randint(0, CACHE_SIZE - h)
        im = im.crop((x, y, x + w, y + h))
    im = im.resize((INPUT_SIZE, INPUT_SIZE), Image.Resampling.BILINEAR)
    if rng.random() < 0.5:
        im = ImageOps.mirror(im)
    if rng.random() < 0.3:
        im = im.transpose(rng.choice([Image.Transpose.ROTATE_90, Image.Transpose.ROTATE_180, Image.Transpose.ROTATE_270]))
    for enhance in (ImageEnhance.Brightness, ImageEnhance.Contrast, ImageEnhance.Color):
        im = enhance(im).enhance(rng.uniform(0.65, 1.35))
    if rng.random() < 0.25:
        im = im.filter(ImageFilter.GaussianBlur(rng.uniform(0.4, 1.8)))
    if rng.random() < 0.2:  # ảnh độ phân giải thấp
        side = rng.randint(80, 180)
        im = im.resize((side, side), Image.Resampling.BILINEAR).resize((INPUT_SIZE, INPUT_SIZE), Image.Resampling.BILINEAR)
    return im


# ---------------------------------------------------------------- dữ liệu

def read_manifest(root):
    """Ảnh trong my_test được đọc riêng, nên bỏ qua ở đây."""
    with open(root / "data_gate" / "manifest.csv", encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["source"] != "my_test"]
    for r in rows:
        r["file"] = root / r["path"]
        r["y"] = int(r["label"] == "corn")
    return rows


def build_cache(rows, folder, threads):
    """Lưu mọi ảnh 256x256 vào một tệp đọc theo kiểu memmap để không tốn RAM."""
    folder.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha1("\n".join(r["path"] for r in rows).encode("utf-8")).hexdigest()
    data, done = folder / "images_256.npy", folder / "key.txt"
    if not (done.exists() and data.exists() and done.read_text() == key):
        done.unlink(missing_ok=True)
        out = np.lib.format.open_memmap(data, "w+", np.uint8, (len(rows), CACHE_SIZE, CACHE_SIZE, 3))
        with ThreadPoolExecutor(threads) as pool:
            for start in range(0, len(rows), 256):
                part = rows[start:start + 256]
                for i, im in enumerate(pool.map(load_square, [r["file"] for r in part])):
                    out[start + i] = np.asarray(im)
                if start % 2048 == 0:
                    print(f"  cache {start + len(part)}/{len(rows)}", flush=True)
        out.flush()
        del out
        done.write_text(key)
    return np.load(data, mmap_mode="r")


def batches(items, make, size, threads):
    """Chuẩn bị trước vài batch bằng luồng; không tạo tiến trình phụ nên nhẹ RAM trên Windows."""
    with ThreadPoolExecutor(threads) as pool:
        queue, chunks = [], [items[i:i + size] for i in range(0, len(items), size)]
        for chunk in chunks:
            queue.append([pool.submit(make, i) for i in chunk])
            if len(queue) > 2:
                yield torch.from_numpy(np.stack([f.result() for f in queue.pop(0)]))
        for q in queue:
            yield torch.from_numpy(np.stack([f.result() for f in q]))


# ---------------------------------------------------------------- mô hình

def build_model(pretrained):
    model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, 1)
    return model


def set_train_mode(model):
    model.train()
    for stage in model.features[:FROZEN_STAGES]:
        stage.eval()


@torch.inference_mode()
def predict(model, count, get_image, device, threads):
    """Xác suất là lá ngô của từng ảnh."""
    model.eval()
    probs = [torch.sigmoid(model(x.to(device)).squeeze(1)).cpu()
             for x in batches(list(range(count)), lambda i: to_input(get_image(i)), 32, threads)]
    return torch.cat(probs).numpy() if probs else np.zeros(0, np.float32)


def log_loss(p, y):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def choose_thresholds(p, y, field):
    """Trên validation: ngưỡng nhận thấp nhất đạt cả hai mục tiêu; ngưỡng từ chối gần như không loại ảnh ngô."""
    corn, other = p[y == 1], p[y == 0]
    grid = np.round(np.arange(0.50, 0.991, 0.01), 2)
    keeps = [t for t in grid if (corn >= t).mean() >= TARGET_RECALL]
    good = [t for t in keeps if (other >= t).mean() <= MAX_FALSE_ACCEPT]
    accept = float(good[0] if good else keeps[-1] if keeps else 0.5)
    # Ảnh ngoài ruộng ít hơn nhiều nên phải xét riêng, nếu không lỗi của nhóm này bị số chung che mất.
    lows = [t for t in np.round(np.arange(0.02, accept / 2 + 1e-9, 0.01), 2)
            if (corn < t).mean() <= 0.002 and (not field.any() or (p[field] < t).mean() <= 0.01)]
    return accept, float(lows[-1] if lows else 0.02)


def train(model, rows, images, args, device, ckpt_dir):
    split = {s: [i for i, r in enumerate(rows) if r["split"] == s] for s in ("train", "validation")}
    pool = [i for i in split["train"] if rows[i]["source"] == "coco"] or [i for i in split["train"] if not rows[i]["y"]]
    backgrounds = lambda rng: images[rng.choice(pool)]
    y = np.array([r["y"] for r in rows], np.float32)
    stress = StressImages(rows, images, "validation")

    for stage in model.features[:FROZEN_STAGES]:
        stage.requires_grad_(False)
    params = [p for p in model.parameters() if p.requires_grad]
    # Ảnh ngô ngoài ruộng ít, nên mỗi epoch dùng 3 lần với phép biến đổi khác nhau.
    items = [(i, c) for i in split["train"] for c in range(3 if rows[i]["source"] == "corn_field" else 1)]
    steps = math.ceil(len(items) / args.batch)
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=steps * args.epochs, pct_start=0.15)
    loss_fn = nn.BCEWithLogitsLoss()
    last, best_file = ckpt_dir / "last.pt", ckpt_dir / "best.pt"
    config = {"epochs": args.epochs, "batch": args.batch, "lr": args.lr, "n": len(rows), "items": len(items)}
    start, best, history = 0, math.inf, []
    if last.exists():
        state = torch.load(last, map_location="cpu", weights_only=True)
        if state["config"] == config:
            model.load_state_dict(state["model"])
            opt.load_state_dict(state["opt"])
            sched.load_state_dict(state["sched"])
            start, best, history = state["epoch"], state["best"], state["history"]
            print(f"  chạy tiếp từ epoch {start + 1}")

    for epoch in range(start, args.epochs):
        order = items[:]
        random.Random(f"{SEED}-{epoch}").shuffle(order)
        torch.manual_seed(SEED + epoch)
        make = lambda item: to_input(augment(np.asarray(images[item[0]]), random.Random(f"{SEED}-{epoch}-{item}"), backgrounds))
        set_train_mode(model)
        t0, total = time.time(), 0.0
        for step, x in enumerate(batches(order, make, args.batch, args.threads)):
            target = torch.from_numpy(y[[i for i, _ in order[step * args.batch:(step + 1) * args.batch]]])
            if len(target) < 2:  # BatchNorm cần ít nhất 2 ảnh
                sched.step()
                continue
            loss = loss_fn(model(x.to(device)).squeeze(1), (target * 0.96 + 0.02).to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(params, 5.0)
            opt.step()
            sched.step()
            total += loss.item()
            if step + 1 in (20, 100) or (step + 1) % 200 == 0:
                left = (time.time() - t0) / (step + 1) * (steps * (args.epochs - epoch) - step - 1)
                print(f"  epoch {epoch + 1}/{args.epochs} batch {step + 1}/{steps} loss {total / (step + 1):.4f}"
                      f" | còn khoảng {left / 60:.0f} phút", flush=True)
        val = split["validation"]
        p = predict(model, len(val), lambda k: Image.fromarray(images[val[k]]), device, args.threads)
        ps = predict(model, len(stress), stress.get, device, args.threads)
        score = (log_loss(p, y[val]) + log_loss(ps, stress.y)) / 2
        history.append({"epoch": epoch + 1, "train_loss": total / steps, "val_loss": log_loss(p, y[val]),
                        "val_stress_loss": log_loss(ps, stress.y),
                        "val_accuracy": float(((p >= 0.5) == y[val]).mean()), "minutes": (time.time() - t0) / 60})
        print("  " + json.dumps(history[-1]), flush=True)
        if score < best:
            best = score
            torch.save(model.state_dict(), best_file)
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "epoch": epoch + 1, "best": best, "history": history, "config": config}, last)
    model.load_state_dict(torch.load(best_file, map_location="cpu", weights_only=True))
    return history


# ---------------------------------------------------------------- đánh giá

class StressImages:
    """Ảnh thử thách: ngô được đổi nền trơn thành cảnh thật; ảnh khác được đặt lên nền đen/xám giống bộ ngô."""

    def __init__(self, rows, images, split):
        idx = [i for i, r in enumerate(rows) if r["split"] == split]
        scenes = [i for i in idx if rows[i]["source"] == "coco"] or [i for i in idx if not rows[i]["y"]]
        self.images, self.items = images, []
        for i in idx:
            rng = random.Random(f"{SEED}-stress-{rows[i]['path']}")
            if not rows[i]["y"]:
                self.items.append((i, rng.choice([(0, 0, 0), (150, 142, 152)]), 0))
            elif scenes:
                mask = plain_background(np.asarray(images[i]))
                if mask is not None and mask.mean() <= 0.85:
                    self.items.append((i, None, rng.choice(scenes)))
        self.y = np.array([rows[i]["y"] for i, _, _ in self.items], np.float32)

    def __len__(self):
        return len(self.items)

    def get(self, k):
        i, color, scene = self.items[k]
        rgb = np.asarray(self.images[i])
        if color is None:
            return Image.fromarray(replace_background(rgb, np.asarray(self.images[scene])))
        return on_canvas(Image.fromarray(rgb), 0.75, color)


def wilson(k, n):
    """Khoảng tin cậy 95% của tỷ lệ k/n."""
    if not n:
        return 0.0, 1.0
    z, p = 1.96, k / n
    mid, half = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (mid - half) / (1 + z * z / n), (mid + half) / (1 + z * z / n)


def verdicts(p, accept, reject):
    return np.where(p >= accept, "corn", np.where(p < reject, "not_corn", "unsure"))


def table(groups, accept, reject):
    lines = ["| Nhóm ảnh | Số ảnh | Lá ngô | Không chắc | Không phải lá ngô |", "|---|---:|---:|---:|---:|"]
    for name, p in groups:
        c = Counter(verdicts(p, accept, reject).tolist())
        lines.append(f"| {name} | {len(p)} | " + " | ".join(
            f"{c[k]} ({c[k] / max(len(p), 1):.1%})" for k in ("corn", "unsure", "not_corn")) + " |")
    return "\n".join(lines)


def error_sheet(cases, out):
    """Lưới các ảnh sai hoặc không chắc, ghi nguồn và xác suất."""
    cell, cols = 200, 6
    cases = cases[:36]
    if not cases:
        out.unlink(missing_ok=True)
        return
    sheet = Image.new("RGB", (cols * cell, -(-len(cases) // cols) * (cell + 18)), "white")
    draw, font = ImageDraw.Draw(sheet), ImageFont.load_default(size=13)
    for k, (im, text) in enumerate(cases):
        x, y = k % cols * cell, k // cols * (cell + 18)
        sheet.paste(im.resize((cell - 4, cell - 4)), (x, y))
        draw.text((x + 2, y + cell - 3), text, fill="black", font=font)
    sheet.save(out, quality=88)


def compare(old, new_result, rows, images, device, threads):
    """Chấm checkpoint cũ, với ngưỡng đã lưu của nó, trên đúng các ảnh dùng để chấm bản mới."""
    model = build_model(False)
    model.load_state_dict(old["model"])
    model.to(device)
    lines = ["", "## Mô hình cũ trên cùng tập ảnh", ""]
    for s, title in (("validation", "Validation"), ("test", "Test")):
        idx = [i for i, r in enumerate(rows) if r["split"] == s]
        p = predict(model, len(idx), lambda k: Image.fromarray(images[idx[k]]), device, threads)
        by = defaultdict(list)
        for i, v in zip(idx, p):
            by[rows[i]["source"]].append(v)
        lines += [f"### {title}", "", table([(k, np.array(v)) for k, v in sorted(by.items())], old["accept"], old["reject"]), ""]
        kept = sum(int((np.array(v) >= old["accept"]).sum()) for k, v in by.items() if k.startswith("corn"))
        wrong = sum(int((np.array(v) >= old["accept"]).sum()) for k, v in by.items() if not k.startswith("corn"))
        new = new_result[s]
        lines += [f"- Giữ được lá ngô: cũ {kept}/{new['corn']}, mới {new['corn_accepted']}/{new['corn']}.",
                  f"- Nhận nhầm ảnh khác thành lá ngô: cũ {wrong}/{new['not_corn']}, mới {new['false_accepted']}/{new['not_corn']}.", ""]
    return "\n".join(lines)


def evaluate(model, rows, images, root, device, threads, eval_dir, tag):
    y = np.array([r["y"] for r in rows])
    probs = {}
    for s in ("validation", "test"):
        idx = [i for i, r in enumerate(rows) if r["split"] == s]
        probs[s] = (np.array(idx), predict(model, len(idx), lambda k: Image.fromarray(images[idx[k]]), device, threads))
    val = probs["validation"][0]
    accept, reject = choose_thresholds(probs["validation"][1], y[val], np.array([rows[i]["source"] == "corn_field" for i in val]))
    lines = ["# Kết quả mô hình Bước 0 (lá ngô / không phải lá ngô)", "",
             f"Ngưỡng chọn trên validation: xác suất >= {accept:.2f} là \"Lá ngô\", < {reject:.2f} là \"Không phải lá ngô\", "
             "ở giữa là \"Không chắc\"."]
    result, cases = {"accept": accept, "reject": reject}, []
    for s, title in (("validation", "Validation"), ("test", "Test")):
        idx, p = probs[s]
        by = defaultdict(list)
        for i, v in zip(idx, p):
            by[rows[i]["source"]].append(v)
        lines += ["", f"## {title}", "", table([(k, np.array(v)) for k, v in sorted(by.items())], accept, reject)]
        corn, other = p[y[idx] == 1], p[y[idx] == 0]
        kept, wrong = int((corn >= accept).sum()), int((other >= accept).sum())
        lo, hi = wilson(kept, len(corn))
        flo, fhi = wilson(wrong, len(other))
        result[s] = {"corn_accepted": kept, "corn": len(corn), "false_accepted": wrong, "not_corn": len(other)}
        lines += ["", f"- Giữ được {kept}/{len(corn)} ảnh lá ngô ({kept / max(len(corn), 1):.2%}; khoảng tin cậy 95%: {lo:.2%} đến {hi:.2%}). "
                      "\"Không chắc\" được tính là không giữ.",
                  f"- Nhận nhầm {wrong}/{len(other)} ảnh khác thành lá ngô ({wrong / max(len(other), 1):.2%}; "
                  f"khoảng tin cậy 95%: {flo:.2%} đến {fhi:.2%})."]
        if s == "test":
            for i, v in zip(idx, p):
                verdict = verdicts(np.array([v]), accept, reject)[0]
                if verdict != rows[i]["label"]:
                    cases.append((Image.fromarray(images[i]), f"{rows[i]['source']} p={v:.2f}"))

    stress = StressImages(rows, images, "test")
    p = predict(model, len(stress), stress.get, device, threads)
    lines += ["", "## Thử đổi nền trên ảnh test", "",
              table([("Ngô, nền trơn được thay bằng cảnh COCO", p[stress.y == 1]),
                     ("Ảnh khác, đặt trên nền đen/xám", p[stress.y == 0])], accept, reject)]

    files = [(f, label) for label in ("corn", "not_corn")
             for f in sorted((root / "data_gate" / "my_test" / label).rglob("*")) if f.suffix.lower() in IMAGE_EXTS]
    lines += ["", "## Ảnh tự chụp (my_test)", ""]
    if files:
        p = predict(model, len(files), lambda k: load_square(files[k][0]), device, threads)
        groups = [(name, np.array([v for v, (_, lb) in zip(p, files) if lb == lb0], np.float32))
                  for lb0, name in (("corn", "Lá ngô"), ("not_corn", "Không phải lá ngô"))]
        lines.append(table([g for g in groups if len(g[1])], accept, reject))
        for v, (f, label) in zip(p, files):
            if verdicts(np.array([v]), accept, reject)[0] != label:
                cases.insert(0, (load_square(f), f"my_test/{label} p={v:.2f}"))
    else:
        lines.append("Chưa có ảnh, nên chưa biết mô hình chạy thế nào trên ảnh thực tế.")
    eval_dir.mkdir(parents=True, exist_ok=True)
    error_sheet(cases, eval_dir / f"step0_errors{tag}.jpg")
    (eval_dir / f"step0_report{tag}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines))
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--threads", type=int, default=4, help="số luồng chuẩn bị ảnh")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--no-pretrained", action="store_true", help="chỉ để thử code khi không có mạng")
    ap.add_argument("--tag", default="", help="hậu tố cho tên tệp kết quả, để không ghi đè bản trước")
    ap.add_argument("--compare", type=Path, help="checkpoint cũ cần chấm trên cùng tập ảnh")
    args = ap.parse_args()
    tag = f"_{args.tag}" if args.tag else ""
    root = args.root.resolve()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    final = root / "outputs" / "checkpoints" / f"step0_corn_gate_effnet_b0{tag}.pt"
    work = root / "data_gate" / f"train_gate{tag}"
    rows = read_manifest(root)
    print(f"{len(rows)} ảnh, thiết bị: {device}")
    images = build_cache(rows, work, args.threads)
    if args.eval_only:
        state = torch.load(final, map_location="cpu", weights_only=True)
        model = build_model(False)
        model.load_state_dict(state["model"])
        history = state["history"]
    else:
        model = build_model(not args.no_pretrained)
    model.to(device)
    if not args.eval_only:
        history = train(model, rows, images, args, device, work)
    result = evaluate(model, rows, images, root, device, args.threads, root / "outputs" / "eval", tag)
    if args.compare:
        text = compare(torch.load(args.compare, map_location="cpu", weights_only=True), result, rows, images, device, args.threads)
        print(text)
        with open(root / "outputs" / "eval" / f"step0_report{tag}.md", "a", encoding="utf-8") as f:
            f.write(text)
    if not args.eval_only:
        final.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"model": model.state_dict(), "accept": result["accept"], "reject": result["reject"],
                    "cache_size": CACHE_SIZE, "input_size": INPUT_SIZE, "history": history, "result": result}, final)
        print(f"\nĐã lưu {final}")


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    main()
