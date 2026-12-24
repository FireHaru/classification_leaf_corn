#!/usr/bin/env python3
"""Tải và chuẩn bị dữ liệu "không phải lá ngô" cho Bước 0 (cổng lọc ảnh).

Chạy ở thư mục gốc của dự án:
    pip install numpy Pillow
    python prepare_gate_data.py                 # tải + chuẩn bị
    python prepare_gate_data.py --skip-download # chỉ dùng dữ liệu đã có trong data_gate/raw

Chạy lại được: nguồn đã tải xong không tải lại, cùng dữ liệu thì cho cùng kết quả (seed 42).
Nguồn nào tải lỗi thì bị bỏ qua và được báo ở cuối, không thay bằng nguồn khác.
Khi đó hãy tải tay từ link trong SOURCES.md, đặt tệp vào data_gate/raw/<nguồn>/ rồi chạy lại.

Mã thoát: 0 = đủ dữ liệu, 2 = còn thiếu (xem phần CẦN XỬ LÝ).
"""
import argparse
import csv
import hashlib
import io
import json
import os
import random
import re
import shutil
import stat
import subprocess
import sys
import urllib.error
import urllib.request
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

SEED = 42
MIN_FREE_GB = 10
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
SPLITS = ("train", "validation", "test")  # cùng tên split với data_v2/manifest.csv
MIN_SIDE = 64          # ảnh có cạnh ngắn hơn mức này coi như hỏng
NEAR_DUP_BITS = 6      # dHash 64 bit khác nhau tối đa bấy nhiêu bit...
NEAR_DUP_CORR = 0.95   # ...và ảnh thu nhỏ 32x32 tương quan ít nhất bấy nhiêu
# Ảnh bị bỏ sau khi xem bằng mắt: 12 ký tự đầu của SHA-1 -> lý do. Không chọn ảnh khác thay thế.
EXCLUDED = {"54e7fb9c3e22": "bỏ khi duyệt: có lá giống lá ngô"}

SOURCES = {
    "coco": {
        "title": "COCO val2017",
        "page": "https://cocodataset.org/#download",
        "url": "http://images.cocodataset.org/zips/val2017.zip",
        "count": 2000,
        "license": "Ảnh: theo Flickr Terms of Use, mỗi ảnh có giấy phép riêng do người chụp chọn; "
                   "COCO không giữ bản quyền ảnh. Annotation: CC BY 4.0 (không dùng ở đây).",
        "clear": False,
    },
    "plantdoc": {
        "title": "PlantDoc (Cropped-PlantDoc)",
        "page": "https://github.com/pratikkayal/PlantDoc-Dataset",
        "url": "https://github.com/pratikkayal/PlantDoc-Dataset",
        "count": 1000,
        "license": "CC BY 4.0 (LICENSE.txt trong repo). Ảnh được tác giả thu thập từ internet.",
        "clear": True,
    },
    "rice": {
        "title": "Lá lúa (Mendeley Data kx9rx8p2mz)",
        "page": "https://data.mendeley.com/datasets/kx9rx8p2mz",
        "mendeley": "kx9rx8p2mz",
        "count": 500,
    },
    "sugarcane": {
        "title": "Lá mía (Mendeley Data 9424skmnrk)",
        "page": "https://data.mendeley.com/datasets/9424skmnrk",
        "mendeley": "9424skmnrk",
        "count": 500,
    },
}
CORN_RE = re.compile(r"corn|maize", re.I)
# Dấu hiệu ảnh augment trong tên thư mục/tệp; chỉ áp dụng cho hai bộ lá chụp thực địa.
AUG_RE = re.compile(
    r"(?<![a-z])(aug(ment(ed|ation)?)?|[hv]?flip(ped)?|rot(at(ed|e|ion))?|mirror(ed)?|"
    r"noisy|noise|blur(red)?|bright(ness|ened)?|zoom(ed)?|shear(ed)?)(?![a-z])", re.I)
AUG_SOURCES = {"rice", "sugarcane"}


class SourceError(Exception):
    """Nguồn không dùng được; người dùng cần tải tay."""


# ---------------------------------------------------------------- tải về

def open_url(url, headers=None):
    req = urllib.request.Request(url, headers={"User-Agent": "prepare-gate-data/1.0", **(headers or {})})
    return urllib.request.urlopen(req, timeout=60)


def download(url, target):
    """Tải có nối tiếp: tệp dở nằm ở <tên>.part."""
    if target.exists():
        return target
    part = target.with_name(target.name + ".part")
    target.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(4):
        have = part.stat().st_size if part.exists() else 0
        try:
            with open_url(url, {"Range": f"bytes={have}-"} if have else None) as r:
                if "text/html" in (r.headers.get("Content-Type") or ""):
                    raise SourceError(f"{url} trả về trang web thay vì tệp (có thể cần đăng nhập)")
                resumed = have and r.status == 206
                length = r.headers.get("Content-Length")
                total = int(length) + (have if resumed else 0) if length else None
                done = have if resumed else 0
                shown = -1
                with open(part, "ab" if resumed else "wb") as f:
                    while chunk := r.read(1 << 20):
                        f.write(chunk)
                        done += len(chunk)
                        pct = done * 10 // total if total else -1
                        if pct != shown:
                            shown = pct
                            print(f"    {target.name}: {done / 1e6:.0f} MB" + (f" / {total / 1e6:.0f} MB" if total else ""), flush=True)
            if total and done < total:
                continue  # đứt giữa chừng, lần sau tải tiếp
            part.replace(target)
            return target
        except urllib.error.HTTPError as e:
            if e.code == 416 and part.exists():
                part.unlink()
                continue
            raise SourceError(f"HTTP {e.code} khi tải {url}") from e
        except OSError as e:
            if attempt == 3:
                raise SourceError(f"không tải được {url}: {e}") from e
    raise SourceError(f"tải {url} bị đứt nhiều lần")


def safe_member(name):
    """Đổi tên trong zip thành đường dẫn hợp lệ trên Windows, không thoát ra ngoài thư mục đích."""
    parts = []
    for p in PurePosixPath(name.replace("\\", "/")).parts:
        if p in ("/", "..", "."):
            continue
        clean = re.sub(r'[<>:"|?*\x00-\x1f%&=]', "_", p).rstrip(" .") or "_"
        if len(clean) > 80:
            stem, ext = os.path.splitext(clean)
            ext = ext if len(ext) <= 6 else ""
            keep = "_corn" if CORN_RE.search(p) and not CORN_RE.search(stem[:60]) else ""  # để vẫn lọc được ảnh ngô
            clean = stem[:60] + keep + "_" + hashlib.sha1(p.encode("utf-8")).hexdigest()[:10] + ext
        parts.append(clean)
    return Path(*parts) if parts else None


def extract_images(zf, dest, depth=0):
    """Giải nén ảnh (và zip lồng bên trong). Trả về số ảnh."""
    n = 0
    for info in zf.infolist():
        rel = safe_member(info.filename)
        if info.is_dir() or rel is None or "__MACOSX" in info.filename:
            continue
        ext = rel.suffix.lower()
        if ext in IMAGE_EXTS:
            out = dest / rel
            out.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src, open(out, "wb") as dst:
                shutil.copyfileobj(src, dst)
            n += 1
        elif ext == ".zip" and depth < 3:
            with zf.open(info) as src, zipfile.ZipFile(io.BytesIO(src.read())) as inner:
                n += extract_images(inner, dest / rel.with_suffix(""), depth + 1)
    return n


def extract_rar(archive, dest):
    """Python không đọc được .rar nên dùng công cụ có sẵn trên máy (Windows 10+ có tar.exe đọc được)."""
    dest.mkdir(parents=True, exist_ok=True)
    a, d = str(archive), str(dest)
    commands = [["bsdtar", "-xf", a, "-C", d], ["tar", "-xf", a, "-C", d], ["7z", "x", "-y", f"-o{d}", a],
                [r"C:\Program Files\7-Zip\7z.exe", "x", "-y", f"-o{d}", a], ["unrar", "x", "-y", a, d + os.sep]]
    for cmd in commands:
        if shutil.which(cmd[0]) and subprocess.run(cmd, capture_output=True).returncode == 0:
            return
    remove_tree(dest)
    raise SourceError(f"không giải nén được {archive.name}; hãy cài 7-Zip hoặc tự giải nén vào {dest}")


def remove_tree(path):
    def retry(func, p, _):
        os.chmod(p, stat.S_IWRITE)  # tệp .git trên Windows là chỉ-đọc
        func(p)
    if path.exists():
        shutil.rmtree(path, onerror=retry)


def fetch_plantdoc(raw, cfg):
    repo = raw / "repo"
    if shutil.which("git"):
        r = subprocess.run(["git", "clone", "--quiet", "--depth", "1", cfg["url"], str(repo)],
                           capture_output=True, text=True)
        if r.returncode == 0:
            return
        print("    git clone lỗi, chuyển sang tải zip:", (r.stderr.strip().splitlines() or ["?"])[-1])
        remove_tree(repo)
    download(cfg["url"] + "/archive/refs/heads/master.zip", raw / "PlantDoc-Dataset-master.zip")


def fetch_mendeley(raw, cfg):
    ds = cfg["mendeley"]
    api = "https://data.mendeley.com/public-api"
    try:
        with open_url(f"{api}/datasets/{ds}") as r:
            meta = json.load(r)
        version = meta.get("version", 1)
        with open_url(f"{api}/datasets/{ds}/files?folder_id=root&version={version}") as r:
            files = json.load(r)
    except (OSError, ValueError) as e:
        raise SourceError(f"không đọc được {cfg['page']}: {e}") from e
    (raw / "metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    if files:
        for f in files:
            target = download(f["content_details"]["download_url"], raw / safe_member(f["filename"]))
            sha = hashlib.sha256()
            with open(target, "rb") as fh:
                while chunk := fh.read(1 << 20):
                    sha.update(chunk)
            if sha.hexdigest() != f["content_details"]["sha256_hash"]:
                target.unlink()
                raise SourceError(f"{target.name} tải về không khớp mã kiểm tra SHA-256")
    else:  # ảnh nằm trong thư mục con: tải cả bộ dưới dạng zip
        download(f"{api}/zip/{ds}/download/{version}", raw / f"{ds}-{version}.zip")


def prepare_source(name, cfg, raw_root, skip_download):
    """Bảo đảm raw/<nguồn> có ảnh đã giải nén. Trả về danh sách đường dẫn ảnh."""
    raw = raw_root / name
    raw.mkdir(parents=True, exist_ok=True)
    done = raw / ".done"
    if not done.exists():
        manual = [p for p in raw.rglob("*") if p.suffix.lower() in IMAGE_EXTS | {".zip", ".rar"}]
        if manual:
            print(f"  {name}: dùng dữ liệu đã có sẵn trong {raw}")
        elif skip_download:
            raise SourceError("chưa có dữ liệu trong raw/ và đang chạy --skip-download")
        else:
            print(f"  {name}: đang tải từ {cfg['page']}")
            if name == "plantdoc":
                fetch_plantdoc(raw, cfg)
            elif "mendeley" in cfg:
                fetch_mendeley(raw, cfg)
            else:
                download(cfg["url"], raw / cfg["url"].rsplit("/", 1)[-1])
        for z in sorted(raw.glob("*.zip")):
            print(f"    giải nén {z.name}")
            try:
                with zipfile.ZipFile(z) as zf:
                    extract_images(zf, raw / "extracted" / z.stem)
            except zipfile.BadZipFile as e:
                raise SourceError(f"{z} bị hỏng, hãy xóa và tải lại") from e
        for z in sorted(raw.glob("*.rar")):
            if not (raw / "extracted" / z.stem).is_dir():
                print(f"    giải nén {z.name}")
                extract_rar(z, raw / "extracted" / z.stem)
    # Bỏ ảnh minh họa của repo (nằm ngoài train/ và test/)
    images = sorted(p for p in raw.rglob("*") if p.suffix.lower() in IMAGE_EXTS and ".git" not in p.parts
                    and not (name == "plantdoc" and not {"train", "test"} & {x.lower() for x in p.relative_to(raw).parts[:-1]}))
    if not images:
        others = ", ".join(sorted(p.name for p in raw.iterdir() if p.name != "metadata.json")) or "trống"
        raise SourceError(f"không thấy ảnh nào trong {raw} ({others})")
    done.touch()
    return images


# ---------------------------------------------------------------- lọc ảnh

def fingerprint(path):
    """(sha1, ảnh 32x32 của 8 phép xoay/lật, dHash tương ứng) hoặc None nếu ảnh hỏng."""
    try:
        data = Path(path).read_bytes()
        with Image.open(io.BytesIO(data)) as im:
            im.load()
            if min(im.size) < MIN_SIDE:
                return None
            gray = ImageOps.exif_transpose(im).convert("RGB").convert("L")
            small = np.asarray(gray.resize((32, 32), Image.Resampling.BOX), dtype=np.float32)
    except Exception:  # PIL ném nhiều loại lỗi khác nhau với tệp hỏng
        return None
    thumbs, hashes = [], []
    for k in range(8):
        v = np.rot90(small if k < 4 else small[:, ::-1], k % 4)
        h = np.asarray(Image.fromarray(v.copy()).resize((9, 8), Image.Resampling.BOX))
        hashes.append(np.packbits(h[:, 1:] > h[:, :-1]))
        z = v - v.mean()
        thumbs.append((z / (np.linalg.norm(z) + 1e-6)).ravel())
    return hashlib.sha1(data).hexdigest(), np.stack(thumbs), np.stack(hashes)


POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


class SeenImages:
    """Bộ nhớ ảnh đã nhận, để tìm ảnh trùng, gần trùng và bản xoay/lật."""

    def __init__(self):
        self.sha, self.n = {}, 0
        self.hashes = np.empty((256, 8), np.uint8)
        self.thumbs = np.empty((256, 1024), np.float32)
        self.paths = []

    def match(self, fp):
        """Trả về (kiểu trùng, đường dẫn ảnh đã có) hoặc None."""
        sha, thumbs, hashes = fp
        if sha in self.sha:
            return "trùng", self.sha[sha]
        if self.n:
            known = self.hashes[:self.n]
            for k in range(8):
                near = np.flatnonzero(POPCOUNT[known ^ hashes[k]].sum(1) <= NEAR_DUP_BITS)
                if len(near):
                    corr = self.thumbs[near] @ thumbs[k]
                    if corr.max() >= NEAR_DUP_CORR:
                        return ("gần trùng" if k == 0 else "bản xoay/lật"), self.paths[near[corr.argmax()]]
        return None

    def add(self, fp, path):
        if self.n == len(self.hashes):
            self.hashes = np.concatenate([self.hashes, np.empty_like(self.hashes)])
            self.thumbs = np.concatenate([self.thumbs, np.empty_like(self.thumbs)])
        self.hashes[self.n], self.thumbs[self.n] = fp[2][0], fp[1][0]
        self.paths.append(path)
        self.sha.setdefault(fp[0], path)
        self.n += 1


def fingerprints(paths):
    with ThreadPoolExecutor(os.cpu_count()) as pool:
        yield from zip(paths, pool.map(fingerprint, paths))


def clean_source(name, images, raw_root, seen, log):
    """Trả về [(đường dẫn, sha1)] của ảnh dùng được và ghi lý do loại từng ảnh."""
    kept, candidates, dropped = [], [], Counter()

    def drop(path, reason, other=""):
        dropped[reason] += 1
        log.append([path.relative_to(raw_root).as_posix(), name, reason, str(other)])

    for p in images:
        rel = p.relative_to(raw_root / name).as_posix()
        if CORN_RE.search(rel):
            drop(p, "ảnh ngô")
        elif name in AUG_SOURCES and AUG_RE.search(rel.replace("_", " ")):
            drop(p, "tên ghi augment")
        else:
            candidates.append(p)
    # Xếp theo nội dung ảnh (sha1) để máy nào, cách tải nào cũng chọn ra cùng một tập
    checked = list(fingerprints(candidates))
    for p, fp in sorted(checked, key=lambda c: (c[1][0] if c[1] else "", c[0].as_posix())):
        if fp is None:
            drop(p, "ảnh lỗi")
        elif hit := seen.match(fp):
            drop(p, *hit)
        else:
            seen.add(fp, p.relative_to(raw_root).as_posix())
            kept.append((p, fp[0]))
    print(f"  {name}: {len(images)} ảnh gốc, dùng được {len(kept)}; loại {dict(dropped) or 0}")
    return kept


def split_names(n):
    n_train, n_val = round(n * 0.70), round(n * 0.15)
    return ["train"] * n_train + ["validation"] * n_val + ["test"] * (n - n_train - n_val)


# ---------------------------------------------------------------- dữ liệu ngô và my_test

def load_positives(root, handoff, manifest=None):
    """Đọc manifest ảnh ngô cũ, giữ nguyên split."""
    manifest = manifest or root / "data_v2" / "manifest.csv"
    label_zip = handoff / "Corn_Pixel_Labels_4184_v2.zip"
    if manifest.exists():
        text = manifest.read_text(encoding="utf-8-sig")
    elif label_zip.exists():
        with zipfile.ZipFile(label_zip) as zf:
            text = zf.read("Corn_Pixel_Labels_4184_v2/manifest.csv").decode("utf-8-sig")
    else:
        raise SourceError(f"không thấy {manifest} hoặc {label_zip}")
    rows, missing = [], 0
    for r in csv.DictReader(io.StringIO(text)):
        if r["split"] not in SPLITS:
            raise SourceError(f"split lạ trong manifest cũ: {r['split']!r}")
        # image_path có bản ghi "images/...", có bản ghi "classification/images/..."
        path = next((p for p in (handoff / "classification" / r["image_path"], handoff / r["image_path"]) if p.exists()), None)
        if path:
            rows.append((path, r["split"]))
        else:
            missing += 1
    if not rows:
        raise SourceError(f"có manifest nhưng không thấy ảnh nào trong {handoff / 'classification'}")
    return rows, missing


def load_my_test(folder):
    """my_test/corn và my_test/not_corn cho nhãn; ảnh nằm chỗ khác không có nhãn."""
    out = []
    if folder.is_dir():
        for p in sorted(folder.rglob("*")):
            if p.suffix.lower() in IMAGE_EXTS:
                top = p.relative_to(folder).parts[0].lower()
                out.append((p, top if top in ("corn", "not_corn") else ""))
    return out


# ---------------------------------------------------------------- báo cáo

def write_sources(path, raw_root, status):
    lines = ["# Nguồn dữ liệu của data_gate", ""]
    unclear = []
    for name, cfg in SOURCES.items():
        lic, clear, extra = cfg.get("license"), cfg.get("clear", False), []
        meta_file = raw_root / name / "metadata.json"
        if meta_file.exists():
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
            info = meta.get("data_licence") or {}
            lic = " ".join(x for x in (info.get("full_name") or info.get("short_name"), info.get("url")) if x)
            clear = bool(lic)
            extra = [f"- Tên bộ dữ liệu: {meta.get('name')}", f"- Phiên bản: {meta.get('version')}",
                     f"- DOI: {(meta.get('doi') or {}).get('id')}"]
        if not clear:
            unclear.append(name)
        lines += [f"## {name}: {cfg['title']}", f"- Link: {cfg['page']}"]
        if "url" in cfg and cfg["url"] != cfg["page"]:
            lines.append(f"- Tệp tải: {cfg['url']}")
        lines += extra + [f"- Giấy phép: {lic or 'CHƯA RÕ, hãy xem trên trang nguồn'}", f"- Tình trạng: {status[name]}", ""]
    path.write_text("\n".join(lines), encoding="utf-8")
    return unclear


def summary_table(rows):
    counts = Counter((r[2], r[1], r[3]) for r in rows)
    groups = sorted({k[:2] for k in counts}, key=lambda g: (g[1], g[0]))
    head = "| Nguồn | Nhãn | " + " | ".join(SPLITS) + " | Tổng |"
    out = [head, "|---|---|" + "---:|" * (len(SPLITS) + 1)]
    for g in groups + [None]:
        c = [sum(v for k, v in counts.items() if (g is None or k[:2] == g) and k[2] == s) for s in SPLITS]
        label = "**Tổng** | " if g is None else f"{g[0]} | {g[1] or '(chưa có nhãn)'}"
        out.append(f"| {label} | " + " | ".join(map(str, c)) + f" | {sum(c)} |")
    return "\n".join(out)


def contact_sheet(name, paths, out, cols=6, rows=4, cell=200):
    picks = random.Random(SEED).sample(paths, min(cols * rows, len(paths)))
    sheet = Image.new("RGB", (cols * cell, 36 + -(-len(picks) // cols) * cell), "white")
    ImageDraw.Draw(sheet).text((8, 8), f"{name} - {len(picks)}/{len(paths)}", fill="black", font=ImageFont.load_default(size=20))
    for i, p in enumerate(picks):
        with Image.open(p) as im:
            thumb = ImageOps.fit(ImageOps.exif_transpose(im).convert("RGB"), (cell - 6, cell - 6))
        sheet.paste(thumb, (i % cols * cell + 3, 36 + i // cols * cell + 3))
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out, quality=88)


def ignore_data_gate(root):
    f = root / ".gitignore"
    text = f.read_text(encoding="utf-8") if f.exists() else ""
    if "data_gate/" not in (line.strip().lstrip("/") for line in text.splitlines()):
        f.write_text(text + ("" if not text or text.endswith("\n") else "\n") + "\n# Dữ liệu Bước 0\ndata_gate/\n", encoding="utf-8")


# ---------------------------------------------------------------- chính

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parent, help="thư mục gốc dự án")
    ap.add_argument("--handoff", type=Path, help="thư mục Ban_Giao_Du_Lieu_Cuong_2026_11_21 nếu không nằm trong gốc dự án")
    ap.add_argument("--positive-manifest", type=Path, help="manifest.csv của ảnh ngô nếu không phải data_v2/manifest.csv")
    ap.add_argument("--skip-download", action="store_true", help="không tải gì, chỉ dùng data_gate/raw")
    args = ap.parse_args()
    root = args.root.resolve()
    handoff = (args.handoff or root / "Ban_Giao_Du_Lieu_Cuong_2026_11_21").resolve()
    gate, raw_root, neg_root = root / "data_gate", root / "data_gate" / "raw", root / "data_gate" / "not_corn"
    raw_root.mkdir(parents=True, exist_ok=True)
    ignore_data_gate(root)

    def show(p):  # đường dẫn trong manifest: tương đối với gốc dự án khi có thể
        return p.relative_to(root).as_posix() if p.is_relative_to(root) else p.as_posix()

    print("1. Tải dữ liệu")
    todo = [n for n in SOURCES if not (raw_root / n / ".done").exists()]
    free = shutil.disk_usage(raw_root).free / 1024**3
    print(f"  Ổ đĩa còn trống {free:.1f} GB")
    if todo and not args.skip_download and free < MIN_FREE_GB:
        sys.exit(f"Dừng: cần ít nhất {MIN_FREE_GB} GB trống.")
    problems, status, images = [], {}, {}
    for name, cfg in SOURCES.items():
        try:
            images[name] = prepare_source(name, cfg, raw_root, args.skip_download)
            status[name] = f"đã có {len(images[name])} ảnh gốc"
        except SourceError as e:
            status[name] = f"CHƯA CÓ ({e})"
            has_archive = any((raw_root / name).glob("*.rar"))
            fix = "Sau đó" if has_archive else f"Hãy tải tay từ {cfg.get('url') or cfg['page']} vào {raw_root / name} rồi"
            problems.append(f"{name}: {e}. {fix} chạy lại.")
    unclear = write_sources(gate / "SOURCES.md", raw_root, status)

    print("2. Đọc ảnh ngô và my_test")
    seen, rows, sheets = SeenImages(), [], {}
    my_test = load_my_test(gate / "my_test")
    for (p, label), (_, fp) in zip(my_test, fingerprints([p for p, _ in my_test])):
        if fp is None:
            problems.append(f"my_test: ảnh lỗi {show(p)}")
            continue
        rows.append([show(p), label, "my_test", "test"])
        seen.add(fp, show(p))
    unlabeled = sum(r[1] == "" for r in rows)
    if unlabeled:
        problems.append(f"my_test: {unlabeled} ảnh chưa có nhãn; hãy đặt vào my_test/corn hoặc my_test/not_corn.")
    try:
        positives, missing = load_positives(root, handoff, args.positive_manifest)
        bad = leaked = 0
        for (p, split), (_, fp) in zip(positives, fingerprints([p for p, _ in positives])):
            if fp is None:
                bad += 1
                continue
            hit = seen.match(fp)
            if hit and hit[1].startswith("data_gate/my_test/") and split != "test":
                leaked += 1  # ảnh của my_test không được nằm trong train/validation
                continue
            rows.append([show(p), "corn", "corn", split])
            seen.add(fp, show(p))
        sheets["corn"] = [p for p, _ in positives]
        print(f"  {len(positives)} ảnh ngô, giữ split cũ")
        for n, what in ((missing, "có trong manifest nhưng thiếu tệp"), (bad, "bị lỗi"),
                        (leaked, "trùng my_test nên không đưa vào train/validation")):
            if n:
                problems.append(f"Ảnh ngô: {n} ảnh {what}.")
    except SourceError as e:
        problems.append(f"Ảnh ngô (positive) CHƯA vào manifest: {e}")

    print("3. Lọc và lấy mẫu ảnh không phải ngô")
    log = []
    for name, cfg in SOURCES.items():
        out_dir = neg_root / name
        if out_dir.is_dir():  # xóa kết quả lần chạy trước do script này tạo
            for old in out_dir.iterdir():
                if re.fullmatch(rf"{name}_[0-9a-f]{{12}}\.\w+", old.name):
                    old.unlink()
        if name not in images:
            continue
        kept = clean_source(name, images[name], raw_root, seen, log)
        if len(kept) < cfg["count"]:
            problems.append(f"{name}: chỉ có {len(kept)} ảnh dùng được, thiếu {cfg['count'] - len(kept)} so với {cfg['count']}.")
        picks = random.Random(SEED).sample(kept, min(cfg["count"], len(kept)))
        out_dir.mkdir(parents=True, exist_ok=True)
        for (p, sha), split in zip(picks, split_names(len(picks))):
            if sha[:12] in EXCLUDED:
                log.append([p.relative_to(raw_root).as_posix(), name, EXCLUDED[sha[:12]], ""])
                continue
            target = out_dir / f"{name}_{sha[:12]}{p.suffix.lower()}"
            shutil.copyfile(p, target)
            rows.append([show(target), "not_corn", name, split])
            log.append([p.relative_to(raw_root).as_posix(), name, "đã chọn", show(target)])
            sheets.setdefault(name, []).append(target)

    print("4. Ghi manifest và báo cáo")
    for fname, header, data in (("manifest.csv", ["path", "label", "source", "split"], rows),
                                ("selection_log.csv", ["raw_path", "source", "result", "detail"], log)):
        with open(gate / fname, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerows(data)
    for old in (gate / "preview").glob("*.jpg"):
        old.unlink()
    for name, paths in sheets.items():
        contact_sheet(name, paths, gate / "preview" / f"{name}.jpg")
    if unclear:
        problems.append("Giấy phép chưa rõ hoặc không đồng nhất: " + ", ".join(unclear) + " (xem SOURCES.md).")
    table = summary_table(rows)
    todo_text = "\n".join(f"- {p}" for p in problems) or "- Không có."
    (gate / "summary.md").write_text(f"# Số lượng theo nguồn và split\n\n{table}\n\n## Cần xử lý\n\n{todo_text}\n", encoding="utf-8")
    print(f"\n{table}\n\nCẦN XỬ LÝ:\n{todo_text}")
    return 2 if problems else 0


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")  # cửa sổ lệnh Windows
    sys.exit(main())
