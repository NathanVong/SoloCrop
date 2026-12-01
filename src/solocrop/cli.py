import argparse
from pathlib import Path
import sys

import cv2
from PIL import Image, ImageOps

from .models import prepare
from .vision import Detector, Skip

FORMATS = {".jpg": "JPEG", ".jpeg": "JPEG", ".png": "PNG", ".webp": "WEBP"}


def read_image(path):
    with Image.open(path) as photo:
        if getattr(photo, "is_animated", False):
            raise Skip("動畫圖片")
        return ImageOps.exif_transpose(photo).convert("RGB")


def save_crop(photo, dest):
    # Acquire the name exclusively so parallel runs cannot overwrite one another.
    with dest.open("xb") as out:
        try:
            photo.info.clear()
            photo.save(out, format=FORMATS[dest.suffix.lower()], quality=95)
        except BaseException:
            out.close()
            dest.unlink(missing_ok=True)
            raise


def run(args):
    source = args.folder.resolve(strict=True)
    output = (args.output or source / "solocrop-output").resolve()
    if not source.is_dir() or output == source:
        raise ValueError("請提供相片資料夾，並選用另一個輸出目錄")
    ref = args.reference.resolve(strict=True)
    files = sorted(p for p in source.iterdir() if p.is_file() and p.suffix.lower() in FORMATS
                   and p.resolve() != ref)
    if not files:
        raise ValueError("資料夾沒有可處理的相片")
    detector = Detector(prepare(args.model_dir))
    _, vectors = detector.embeddings(read_image(ref))
    if len(vectors) != 1:
        raise ValueError(f"參考照須有一張可辨識的臉孔，目前偵測到 {len(vectors)} 張")
    output.mkdir(parents=True, exist_ok=True)
    saved = skipped = errors = 0
    for path in files:
        dest = output / path.name
        try:
            if dest.exists():
                raise Skip("輸出檔已存在")
            photo = read_image(path)
            box = detector.crop(photo, vectors[0], args.threshold, args.padding)
            save_crop(photo.crop(box), dest)
            print(f"已輸出 {dest}")
            saved += 1
        except (Skip, FileExistsError) as err:
            print(f"略過 {path.name}｜{err}")
            skipped += 1
        except (OSError, ValueError, RuntimeError, cv2.error, Image.DecompressionBombError) as err:
            print(f"錯誤 {path.name}｜{err}", file=sys.stderr)
            errors += 1
    print(f"已輸出 {saved} 張，略過 {skipped} 張，錯誤 {errors} 張")
    return 1 if errors else 0


def main(argv=None):
    parser = argparse.ArgumentParser(description="依照參考人物裁切整個資料夾的相片。")
    parser.add_argument("folder", type=Path, help="相片資料夾")
    parser.add_argument("--reference", "-r", required=True, type=Path, help="單人參考照")
    parser.add_argument("--output", "-o", type=Path, help="輸出資料夾（預設為輸入目錄下的 solocrop-output）")
    parser.add_argument("--padding", type=float, default=0.04, help="每邊留白比例（預設 0.04）")
    parser.add_argument("--threshold", type=float, default=0.52, help="臉孔比對距離上限，越小越嚴格（預設 0.52）")
    parser.add_argument("--model-dir", type=Path, default=Path.home() / ".solocrop" / "models",
                        help="模型快取目錄")
    args = parser.parse_args(argv)
    if not 0 <= args.padding <= 1 or not 0 < args.threshold <= 1:
        parser.error("padding 須介於 0 和 1，threshold 須大於 0 且不超過 1")
    try:
        return run(args)
    except (OSError, EOFError, ValueError, RuntimeError, cv2.error, Image.DecompressionBombError) as err:
        print(f"SoloCrop｜{err}", file=sys.stderr)
        return 1
