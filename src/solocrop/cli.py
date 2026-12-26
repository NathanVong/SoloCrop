import argparse
from hashlib import blake2b
from pathlib import Path
import stat
import sys

FORMATS = {".jpg": "JPEG", ".jpeg": "JPEG", ".png": "PNG", ".webp": "WEBP"}
DEMO = Path(__file__).resolve().parent / "data" / "demo"


def read_image(path):
    from PIL import Image, ImageOps
    from .vision import Skip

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


def read_reference(path):
    from PIL import Image
    from .vision import Skip, UnusableReference

    try:
        return read_image(path)
    except (Skip, OSError, Image.DecompressionBombError) as err:
        raise UnusableReference(f"Cannot read photo / 無法讀取相片 {err}") from err


def load_references(paths, detector, matcher, segmenter):
    """Keep independent photos and report individual unusable references."""
    from .vision import UnusableReference

    descriptors = []
    seen = set()
    for index, path in enumerate(paths, 1):
        if sys.stderr.isatty():
            print(f"[{index}/{len(paths)}] Reference / 參考照 {path.name}", file=sys.stderr)
        try:
            image = read_reference(path)
            if len(paths) > 1:
                # Copies with different names must not count as two votes.
                key = image.size, blake2b(image.tobytes(), digest_size=16).digest()
                if key in seen:
                    raise UnusableReference("Duplicate photo / 重複的相片")
                seen.add(key)
            descriptors.append(matcher.reference(image, detector, segmenter) if matcher else detector.reference(image))
        except UnusableReference as err:
            if len(paths) == 1:
                raise ValueError(f"{path}｜{err}") from err
            print(f"Skipped reference / 略過參考照 {path}｜{err}", file=sys.stderr)
        except (ValueError, OSError, RuntimeError) as err:
            raise ValueError(f"{path}｜{err}") from err
    if not descriptors:
        raise ValueError("No usable reference portraits / 沒有可用的參考人像")
    return descriptors


def album_jobs(source, output, references, *, recursive, png, reference_folders=()):
    """Collect inputs once and preserve their paths relative to the album."""
    excluded = set(references)
    folders = [source]
    while folders:
        directory = folders.pop()
        for path in directory.iterdir():
            if path == output or (recursive and (path in reference_folders or path.is_symlink())):
                continue
            if recursive and path.is_dir():
                # On Windows a directory junction can loop back into the album.
                if path.resolve() == path:
                    folders.append(path)
            elif path.suffix.lower() in FORMATS and path.is_file() and path.resolve() not in excluded:
                relative = path.relative_to(source)
                dest = output / relative
                if png:
                    dest = dest.with_name(dest.name + ".png")
                yield path, dest


def prepare_cropper(args, references):
    from .models import prepare
    from .vision import Detector, ReferenceSet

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
    descriptors = load_references(references, detector, matcher, segmenter)
    reference = descriptors[0] if len(descriptors) == 1 else ReferenceSet(tuple(descriptors))

    def crop(path):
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
        return cropped

    return crop


def inspect_output(dest):
    info = dest.lstat()
    if not stat.S_ISREG(info.st_mode):
        return "error", None, f"Output path must be a regular file / 輸出路徑須為一般檔案 {dest}"
    if not info.st_size:
        return "error", None, f"Empty output file / 輸出檔為空 {dest}"
    return "existing", dest, "Output already exists / 輸出檔已存在"


def existing_outputs(jobs, source, output, recursive):
    """Validate destinations before processing and find previously written crops."""
    if recursive:
        folders = {dest.parent for _, dest in jobs}
        for folder in folders:
            if folder.resolve() != folder or (source.is_relative_to(output) and folder.is_relative_to(source)):
                raise ValueError(f"Choose a separate output tree / 請另選獨立的輸出目錄 {folder}")
            if folder.exists() and not folder.is_dir():
                raise ValueError(f"Output folder blocked by a file / 輸出目錄與已有檔案同名 {folder}")
    existing = {}
    for _, dest in jobs:
        try:
            existing[dest] = inspect_output(dest)
        except FileNotFoundError:
            continue
    return existing


def process_photo(crop, path, dest):
    import cv2
    from PIL import Image
    from .vision import Skip

    try:
        cropped = crop(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        try:
            save_crop(cropped, dest)
        except FileExistsError:
            # A concurrent batch can complete the same photo during inference.
            return inspect_output(dest)
        return "saved", dest, ""
    except Skip as err:
        return "skipped", None, str(err)
    except (OSError, ValueError, RuntimeError, cv2.error, Image.DecompressionBombError) as err:
        return "error", None, str(err)


def run(args):
    source = args.folder.resolve(strict=True)
    output = (args.output or source / "solocrop-output").resolve()
    if not source.is_dir() or output == source:
        raise ValueError("Choose a photo folder and a separate output directory / 請提供相片資料夾，並選用另一個輸出目錄")
    references = reference_paths(args.reference)
    recursive = getattr(args, "recursive", False)
    png = args.cutout or getattr(args, "group_crop", False) or getattr(args, "reid", False)
    reference_folders = {entry.resolve() for entry in args.reference if entry.is_dir()}
    jobs = sorted(album_jobs(source, output, references, recursive=recursive, png=png,
                             reference_folders=reference_folders))
    if not jobs:
        raise ValueError("No supported photos found / 資料夾沒有可處理的相片")
    existing = existing_outputs(jobs, source, output, recursive)
    output.mkdir(parents=True, exist_ok=True)
    remaining = len(jobs) - len(existing)
    if remaining:
        # Completed albums can generate a review without importing any models.
        import cv2
        from PIL import Image

        if sys.stderr.isatty():
            print(f"Preparing models for {remaining} photos / 正在為 {remaining} 張相片準備模型", file=sys.stderr)
        try:
            crop = prepare_cropper(args, references)
        except (cv2.error, Image.DecompressionBombError) as err:
            raise RuntimeError(str(err)) from err
    review = [] if getattr(args, "review", False) else None
    saved = skipped = errors = 0
    for index, (path, dest) in enumerate(jobs, 1):
        relative = path.relative_to(source)
        progress = f"[{index}/{len(jobs)}] "
        status, result, reason = existing[dest] if dest in existing else process_photo(crop, path, dest)
        if status == "saved":
            print(f"{progress}Saved / 已輸出 {dest}")
            saved += 1
        elif status == "error":
            print(f"{progress}Error / 錯誤 {relative}｜{reason}", file=sys.stderr)
            errors += 1
        else:
            print(f"{progress}Skipped / 略過 {relative}｜{reason}")
            skipped += 1
        if review is not None:
            review.append((status, path, result, reason))
    if review is not None:
        from .review import write_review

        print(f"Review / 核對相片 {write_review(output, review, source_root=source)}")
    print(f"Saved {saved}, skipped {skipped}, errors {errors} / 已輸出 {saved} 張，略過 {skipped} 張，錯誤 {errors} 張")
    return 1 if errors else 0


class ShowVersion(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        from importlib.metadata import PackageNotFoundError, version

        try:
            release = version("solocrop-cli")
        except PackageNotFoundError:
            release = "dev"
        print(f"SoloCrop {release}")
        parser.exit()


class SoloCropParser(argparse.ArgumentParser):
    """Keep argparse's option names and add guidance for common usage errors."""

    def error(self, message):
        if " / " not in message:
            if "not allowed with argument" in message:
                hint = "這兩個選項不能同時使用"
            elif "expected one argument" in message:
                hint = "請在該選項後面提供一個值"
            elif "invalid float value" in message:
                hint = "請輸入有效數字"
            elif "unrecognized arguments" in message:
                hint = "無法辨識這些參數"
            else:
                hint = "請檢查指令參數"
            message = f"{message} / {hint}"
        self.print_usage(sys.stderr)
        self.exit(2, f"SoloCrop｜{message}\nHelp / 使用說明  solocrop -h\n")


def parse_args(argv):
    parser = SoloCropParser(
        prog="solocrop",
        add_help=False,
        usage="%(prog)s -i ALBUM -r REF [-r REF ...] [-o OUT] [-b | -c | -g] [-s] [-R] [options]\n"
              "       %(prog)s -d [-b | -c | -g] [-R] [-o OUT]",
        description="Crop one person across an album. / 從整本相簿裁出指定人物。",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Examples / 範例
  solocrop -dR
  solocrop -i album -r portrait.jpg
  solocrop -i album -r refs -bR -o picks
  solocrop -i album -r refs -bsR -o all-picks
  solocrop -i album -r front.jpg -r side.jpg -c

-b, -c, -g require the cutout extra. / -b、-c、-g 需要 cutout 選用套件。""",
    )
    info = parser.add_argument_group("Information / 資訊")
    info.add_argument("-h", "--help", action="help", help="Show this help / 顯示使用說明")
    info.add_argument("-V", "--version", nargs=0, action=ShowVersion,
                      help="Show version / 顯示版本")
    files = parser.add_argument_group("Files / 檔案")
    source = files.add_mutually_exclusive_group()
    source.add_argument("folder", nargs="?", type=Path, help=argparse.SUPPRESS)
    source.add_argument("-i", "--input", type=Path, metavar="ALBUM",
                        help="Photo folder (or pass ALBUM directly) / 相簿目錄，亦可直接輸入路徑")
    source.add_argument("-d", "--demo", action="store_true",
                        help="Try the six-person photo / 試用內附六人合照")
    files.add_argument("-r", "--reference", action="append", type=Path, metavar="REF",
                       help="One person's photo or folder, repeatable / 同一人的參考照或資料夾，可重複指定")
    files.add_argument("-o", "--output", type=Path, metavar="OUT",
                       help="Output folder / 輸出資料夾 (ALBUM/solocrop-output, demo: ./solocrop-demo)")
    files.add_argument("-s", "--recursive", action="store_true",
                       help="Include subfolders and preserve their paths / 掃描子資料夾並保留目錄結構")
    files.add_argument("-R", "--review", action="store_true",
                       help="Write a local HTML review / 產生本機 HTML 核對頁")
    modes = parser.add_argument_group("PNG modes / PNG 模式").add_mutually_exclusive_group()
    modes.add_argument("-b", "--reid", action="store_true",
                       help="Match face and body appearance / 結合臉孔及全身外觀辨認")
    modes.add_argument("-c", "--cutout", action="store_true",
                       help="Remove the background / 透明去背")
    modes.add_argument("-g", "--group-crop", action="store_true",
                       help="Keep the scene and mask bystanders / 保留場景並遮去旁人")
    tuning = parser.add_argument_group("Settings / 設定")
    tuning.add_argument("-p", "--padding", type=float, default=0.04, metavar="N",
                        help="Margin per side / 每邊留白比例 (0.04)")
    tuning.add_argument("-t", "--threshold", type=float, default=0.52, metavar="N",
                        help="Face distance limit, lower is stricter / 臉孔距離上限，越小越嚴格 (0.52)")
    tuning.add_argument("-m", "--model-dir", type=Path, default=Path.home() / ".solocrop" / "models",
                        metavar="DIR", help="Model cache / 模型快取 (~/.solocrop/models)")
    argv = sys.argv[1:] if argv is None else argv
    args = parser.parse_args(argv or ["-h"])
    if not 0 <= args.padding <= 1 or not 0 < args.threshold <= 1:
        parser.error("Use 0 ≤ padding ≤ 1 and 0 < threshold ≤ 1 / 留白比例須介於 0 和 1，距離上限須大於 0 且不超過 1")
    args.folder = args.input or args.folder
    del args.input
    if args.demo:
        if args.reference:
            parser.error("The demo includes its own reference / 示範已內附參考照，請移除 -r")
        args.folder = DEMO / "album"
        args.reference = [DEMO / "left.png"]
        args.output = args.output or Path("solocrop-demo")
    elif args.folder is None:
        parser.error("Choose -i ALBUM or -d / 請用 -i 指定相簿或用 -d 試跑示範")
    elif not args.reference:
        parser.error("Supply at least one -r REF / 請用 -r 指定至少一張參考照")
    return args


def main(argv=None):
    # Redirected Windows streams can default to a legacy code page.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure") and stream.encoding:
            try:
                "繁體中文".encode(stream.encoding)
            except UnicodeEncodeError:
                stream.reconfigure(encoding="utf-8")
    args = parse_args(argv)
    try:
        return run(args)
    except FileNotFoundError as err:
        print(f"SoloCrop｜File or folder not found / 找不到檔案或資料夾 {err.filename}", file=sys.stderr)
        return 1
    except PermissionError as err:
        print(f"SoloCrop｜Access denied / 沒有存取權限 {err.filename}", file=sys.stderr)
        return 1
    except (OSError, EOFError, ValueError, RuntimeError) as err:
        print(f"SoloCrop｜{err}", file=sys.stderr)
        return 1
