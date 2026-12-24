#!/usr/bin/env python3
"""Thêm ảnh bổ sung (đã duyệt ngày 23/12/2026) vào data_gate để train lại Bước 0.

    python add_extra_data.py --package <thư mục giải nén gói ảnh bổ sung> --field-corn <thư mục images_handheld>

Chạy lại nhiều lần vẫn cho cùng kết quả. Manifest trước khi thêm được giữ ở data_gate/manifest_v1.csv.
Ảnh mới trùng hoặc gần trùng với ảnh đang có thì bị bỏ.
"""
import argparse
import csv
import hashlib
import shutil
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

FIELDS = ["path", "label", "source", "split"]
FIELD_CORN = {"train": 250, "validation": 50, "test": 200}
FIELD_DAYS = {"train": {"08:11", "08:13", "09:07", "09:08"}, "validation": {"09:11"}, "test": {"09:21", "09:23"}}


def small(path):
    with Image.open(path) as im:
        im.draft("RGB", (256, 256))
        a = np.asarray(ImageOps.exif_transpose(im).convert("RGB").resize((24, 24), Image.Resampling.BILINEAR), np.float32).ravel()
    a = a - a.mean()
    return a / (np.linalg.norm(a) + 1e-6)


def spread(items, count):
    """Lấy các phần tử cách đều nhau, vì ảnh chụp liền nhau thường giống nhau."""
    return [items[round(k)] for k in np.linspace(0, len(items) - 1, min(count, len(items)))]


def taken(path):
    """Thời điểm chụp trong EXIF, dạng 2015:09:21 10:20:30; rỗng nếu không có."""
    with Image.open(path) as im:
        exif = im.getexif()
        return str(exif.get_ifd(0x8769).get(36867) or exif.get(306) or "")


def field_corn(folder, out):
    """Chia theo ngày chụp, để ảnh của cùng một buổi không nằm ở hai tập. Ảnh không có ngày thì bỏ."""
    files = sorted((taken(f), f.name, f) for f in folder.rglob("*") if f.suffix.lower() in {".jpg", ".jpeg"})
    blocks = {s: [f for t, _, f in files if t[5:10] in days] for s, days in FIELD_DAYS.items()}
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    rows = []
    for split, block in blocks.items():
        for f in spread(block, FIELD_CORN[split]):
            target = out / f"corn_field_{f.stem}.jpg"
            with Image.open(f) as im:
                im.draft("RGB", (900, 900))
                im = ImageOps.exif_transpose(im).convert("RGB")
            im.thumbnail((448, 448), Image.Resampling.LANCZOS)
            im.save(target, quality=90)
            rows.append({"path": f"data_gate/corn_field/{target.name}", "label": "corn", "source": "corn_field", "split": split})
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    ap.add_argument("--package", type=Path, required=True)
    ap.add_argument("--field-corn", type=Path)
    args = ap.parse_args()
    root, gate = args.root.resolve(), args.root.resolve() / "data_gate"
    first = gate / "manifest_v1.csv"
    if not first.exists():
        shutil.copyfile(gate / "manifest.csv", first)
    with open(first, encoding="utf-8", newline="") as f:
        old = [{k: r[k] for k in FIELDS} for r in csv.DictReader(f)]

    with open(args.package / "extra_manifest.csv", encoding="utf-8", newline="") as f:
        extra = list(csv.DictReader(f))
    for r in extra:
        target = gate / r["path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(args.package / r["path"], target)
        r["path"] = f"data_gate/{r['path']}"
    if args.field_corn:
        extra += field_corn(args.field_corn, gate / "corn_field")

    with ThreadPoolExecutor(4) as pool:
        known = np.stack(list(pool.map(small, [root / r["path"] for r in old if r["source"] != "my_test"])))
        fresh = np.stack(list(pool.map(small, [root / r["path"] for r in extra])))
    # Ảnh nền gần như trơn có thể giống nhau ngẫu nhiên ở 24x24, nên ngưỡng đặt cao.
    nearest = np.concatenate([(fresh[i:i + 256] @ known.T).max(1) for i in range(0, len(fresh), 256)])
    kept = [r for r, s in zip(extra, nearest) if s < 0.97]
    for r, s in zip(extra, nearest):
        if s >= 0.97:
            print(f"  bỏ vì gần trùng ảnh đang có ({s:.3f}): {r['path']}")
            (root / r["path"]).unlink()

    rows = old + [{k: r[k] for k in FIELDS} for r in kept]
    with open(gate / "manifest.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, FIELDS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    for name in ("SOURCES_bo_sung.md", "open_images_credits.csv", "extra_manifest.csv"):
        shutil.copyfile(args.package / name, gate / name)
    hashes = [hashlib.sha1((root / r["path"]).read_bytes()).hexdigest() for r in kept]
    assert len(set(hashes)) == len(hashes), "Có ảnh bổ sung trùng nhau"
    count = Counter((r["source"], r["split"]) for r in rows)
    print("| Nguồn | train | validation | test |\n|---|---:|---:|---:|")
    for source in sorted({r["source"] for r in rows}):
        print(f"| {source} | " + " | ".join(str(count[source, s]) for s in ("train", "validation", "test")) + " |")
    print(f"Tổng {len(rows)} ảnh")


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    main()
