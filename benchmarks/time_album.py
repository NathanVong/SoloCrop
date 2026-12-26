"""Time the guide's three-photo example, including startup, model loading and review."""
import argparse
from pathlib import Path
from shutil import copyfile
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

if __package__:
    from .run_reid import HERE, cpu_environment
else:
    from run_reid import HERE, cpu_environment


def sample(fixtures, model_dir, *, face_only=False):
    examples = fixtures / "face_recognition/examples"
    photos = examples / "knn_examples/test"
    with TemporaryDirectory() as work:
        root = Path(work)
        refs, album, output = root / "refs", root / "album", root / "picks"
        refs.mkdir()
        album.mkdir()
        copyfile(examples / "obama.jpg", refs / "front.jpg")
        copyfile(examples / "obama2.jpg", refs / "side.jpg")
        copyfile(photos / "obama1.jpg", album / "trip-01.jpg")
        copyfile(photos / "obama_and_biden.jpg", album / "trip-02.jpg")
        copyfile(HERE.parent / "docs/gallery/six/album/group.jpg", album / "group.jpg")
        command = [sys.executable, "-m", "solocrop", "-i", album, "-r", refs,
                   "-R" if face_only else "-bR", "-o", output]
        if model_dir:
            command.extend(["-m", model_dir])
        env = cpu_environment()

        def invoke():
            start = perf_counter()
            subprocess.run(command, env=env, check=True, stdout=subprocess.DEVNULL)
            return perf_counter() - start

        fresh = invoke()
        extension = ".jpg" if face_only else ".jpg.png"
        expected = [f"trip-0{i}{extension}" for i in (1, 2)]
        crops = sorted(path for path in output.glob("*") if path.suffix in {".png", ".jpg"})
        if [p.name for p in crops] != expected or not (output / "review.html").is_file():
            raise RuntimeError("Expected two matched photos, one skip and a review")
        # A previous miss would be retried. Time a completed two-photo album
        # separately, using only the matching files in this temporary copy.
        (album / "group.jpg").unlink()
        before = [p.stat().st_mtime_ns for p in crops]
        completed = invoke()
        if [p.stat().st_mtime_ns for p in crops] != before or not (output / "review-2.html").is_file():
            raise RuntimeError("Expected an updated review without rewriting crops")
        return fresh, completed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixtures", type=Path, help="Fixtures from docs/reid-study.md")
    parser.add_argument("--model-dir", type=Path, help="Use an existing SoloCrop model directory")
    parser.add_argument("--face-only", action="store_true", help="Measure rectangular face crops without -b")
    parser.add_argument("--runs", type=int, default=5, help="Measured runs after one warm-up")
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive")
    print("Warming up the model cache", file=sys.stderr, flush=True)
    sample(args.fixtures, args.model_dir, face_only=args.face_only)
    times = []
    print("run,fresh_three_photos_seconds,completed_two_photos_seconds", flush=True)
    for run in range(1, args.runs + 1):
        fresh, completed = sample(args.fixtures, args.model_dir, face_only=args.face_only)
        times.append((fresh, completed))
        print(f"{run},{fresh:.4f},{completed:.4f}", flush=True)
    fresh, completed = map(median, zip(*times))
    print(f"median,{fresh:.4f},{completed:.4f}")


if __name__ == "__main__":
    main()
