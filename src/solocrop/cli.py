import argparse
from pathlib import Path
import sys

import cv2
from PIL import Image, ImageOps

from .models import prepare
from .vision import Detector, ReferenceSet, Skip, UnusableReference

FORMATS = {".jpg": "JPEG", ".jpeg": "JPEG", ".png": "PNG", ".webp": "WEBP"}
DEMO = Path(__file__).resolve().parent / "data" / "demo"


def read_image(path):
    with Image.open(path) as photo:
        if getattr(photo, "is_animated", False):
            raise Skip("Animated image / 動畫圖片")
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


def reference_paths(inputs):
    paths = []
    for entry in inputs:
        entry = entry.resolve(strict=True)
        if entry.is_dir():
            photos = sorted(p for p in entry.iterdir() if p.is_file() and p.suffix.lower() in FORMATS)
            if not photos:
                raise ValueError(f"No supported photos in reference folder / 參考資料夾內沒有支援的相片：{entry}")
            paths.extend(p.resolve(strict=True) for p in photos)
        elif entry.is_file():
            paths.append(entry)
        else:
            raise ValueError(f"Reference must be a photo or folder / 參考路徑須為相片或資料夾：{entry}")
    return tuple(dict.fromkeys(paths))


def run(args):
    source = args.folder.resolve(strict=True)
    output = (args.output or source / "solocrop-output").resolve()
    if not source.is_dir() or output == source:
        raise ValueError("Choose a photo folder and a separate output directory / 請提供相片資料夾，並選用另一個輸出目錄")
    references = reference_paths(args.reference)
    excluded = set(references)
    files = sorted(p for p in source.iterdir() if p.is_file() and p.suffix.lower() in FORMATS
                   and p.resolve() not in excluded)
    if not files:
        raise ValueError("No supported photos found / 資料夾沒有可處理的相片")
    segmenter = matcher = None
    group_crop = getattr(args, "group_crop", False)
    reid = getattr(args, "reid", False)
    if args.cutout or group_crop or reid:
        from .segmentation import Segmenter

        segmenter = Segmenter(args.model_dir)
    if reid:
        from .reid import AppearanceMatcher

        matcher = AppearanceMatcher(args.model_dir)
    detector = Detector(prepare(args.model_dir, include_body=not args.cutout))
    descriptors = []
    for path in references:
        try:
            image = read_image(path)
            descriptors.append(matcher.reference(image, detector, segmenter) if matcher else detector.reference(image))
        except UnusableReference as err:
            if len(references) == 1:
                raise ValueError(f"{path}: {err}") from err
            print(f"Skipped reference / 略過參考照 {path}｜{err}", file=sys.stderr)
        except (ValueError, OSError, RuntimeError, Image.DecompressionBombError) as err:
            raise ValueError(f"{path}: {err}") from err
    if not descriptors:
        raise ValueError("No usable reference portraits / 沒有可用的參考人像")
    reference = descriptors[0] if len(descriptors) == 1 else ReferenceSet(tuple(descriptors))
    output.mkdir(parents=True, exist_ok=True)
    review = [] if getattr(args, "review", False) else None
    saved = skipped = errors = 0
    for path in files:
        dest = output / (f"{path.name}.png" if segmenter else path.name)
        try:
            if dest.exists():
                raise Skip("Output already exists / 輸出檔已存在")
            photo = read_image(path)
            if group_crop or matcher:
                from .segmentation import render_frame

                if matcher:
                    frame, alpha = matcher.frame(
                        photo, detector, descriptors, args.threshold, args.padding, segmenter.predict(photo),
                        segmenter=segmenter,
                    )
                else:
                    frame, alpha = segmenter.group_frame(photo, detector, reference, args.threshold, args.padding)
                cropped = render_frame(photo, alpha, frame)
            elif segmenter:
                cropped = segmenter.cutout(photo, detector, reference, args.threshold, args.padding)
            else:
                cropped = photo.crop(detector.crop(photo, reference, args.threshold, args.padding))
            save_crop(cropped, dest)
            print(f"Saved / 已輸出 {dest}")
            saved += 1
            if review is not None:
                review.append(("saved", path, dest, ""))
        except (Skip, FileExistsError) as err:
            print(f"Skipped / 略過 {path.name}｜{err}")
            skipped += 1
            if review is not None:
                review.append(("skipped", path, None, str(err)))
        except (OSError, ValueError, RuntimeError, cv2.error, Image.DecompressionBombError) as err:
            print(f"Error / 錯誤 {path.name}｜{err}", file=sys.stderr)
            errors += 1
            if review is not None:
                review.append(("error", path, None, str(err)))
    if review is not None:
        from .review import write_review

        print(f"Review / 核對相片 {write_review(output, review)}")
    print(f"Saved {saved}, skipped {skipped}, errors {errors} / 已輸出 {saved} 張，略過 {skipped} 張，錯誤 {errors} 張")
    return 1 if errors else 0


def main(argv=None):
    # Redirected Windows streams can default to a legacy code page.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure") and stream.encoding:
            try:
                "繁體中文".encode(stream.encoding)
            except UnicodeEncodeError:
                stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Crop a folder of photos around a reference person. / 依照參考人物裁切整個資料夾的相片。")
    parser.add_argument("folder", nargs="?", type=Path, help="Photo folder / 相片資料夾")
    parser.add_argument("--reference", "-r", action="append", type=Path,
                        help="Reference photo or folder for one person (repeatable) / 同一人的參考照或資料夾（可重複指定）")
    parser.add_argument("--review", action="store_true",
                        help="Save a local HTML review page / 儲存本機 HTML 核對頁面")
    parser.add_argument("--demo", action="store_true",
                        help="Crop the bundled group photo (default output: ./solocrop-demo) / 裁切內附合照（預設輸出至 ./solocrop-demo）")
    parser.add_argument("--output", "-o", type=Path, help="Output directory (default: solocrop-output inside the photo folder) / 輸出資料夾（預設為輸入目錄下的 solocrop-output）")
    parser.add_argument("--padding", type=float, default=0.04, help="Margin per side (default: 0.04) / 每邊留白比例（預設 0.04）")
    parser.add_argument("--threshold", type=float, default=0.52, help="Maximum face distance; smaller is stricter (default: 0.52) / 臉孔比對距離上限，越小越嚴格（預設 0.52）")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--reid", action="store_true", help="Match reference faces and body appearance before group cropping / 結合臉孔和全身外觀辨認後裁切合照")
    modes.add_argument("--group-crop", action="store_true", help="Retain the scene and mask neighbouring people in a PNG / 保留場景並將旁人變成透明，輸出 PNG")
    modes.add_argument("--cutout", action="store_true",
                        help="Save a transparent PNG of the matched person / 輸出指定人物的透明背景 PNG")
    parser.add_argument("--model-dir", type=Path, default=Path.home() / ".solocrop" / "models",
                        help="Model cache directory / 模型快取目錄")
    args = parser.parse_args(argv)
    if not 0 <= args.padding <= 1 or not 0 < args.threshold <= 1:
        parser.error("Padding must be 0 to 1 and threshold must be above 0 and at most 1 / padding 須介於 0 和 1，threshold 須大於 0 且不超過 1")
    if args.demo:
        if args.folder is not None or args.reference is not None:
            parser.error("Use --demo by itself or specify your own folder and references / 請使用 --demo，或指定自己的相簿與參考照")
        args.folder = DEMO / "album"
        args.reference = [DEMO / "left.png"]
        args.output = args.output or Path("solocrop-demo")
    elif args.folder is None or args.reference is None:
        parser.error("Provide a folder and at least one --reference, or use --demo / 請提供相簿和至少一張參考照，或使用 --demo")
    try:
        return run(args)
    except (OSError, EOFError, ValueError, RuntimeError, cv2.error, Image.DecompressionBombError) as err:
        print(f"SoloCrop｜{err}", file=sys.stderr)
        return 1
