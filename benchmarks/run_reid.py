"""Run SoloCrop's CPU benchmarks and check each success rate independently."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

if __package__:
    from .check_reid import BENCHMARKS, verify
else:
    from check_reid import BENCHMARKS, verify


HERE = Path(__file__).resolve().parent


def cpu_environment():
    return dict(os.environ, PYTHONUTF8="1", OMP_NUM_THREADS="1", OPENCV_FOR_THREADS_NUM="1",
                OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")


def commands(data):
    """Use the public dataset layouts and the pinned photo manifests."""
    davis = data / "DAVIS"
    mot = data / "MOT17" / "train"
    return {
        "deepface": ["multi_reference.py", data / "deepface", "--reid", "--with-bystanders"],
        "face-recognition": ["multi_reference.py", data / "face_recognition", "--reid", "--with-bystanders",
                             "--cases", HERE / "multi-reference-secondary.json"],
        "lfw-portraits": ["portraits.py", data / "lfw"],
        "lfw-sheets": ["portraits.py", data / "lfw", "--sheets"],
        "lfw-held-out-portraits": ["portraits.py", data / "lfw", "--held-out"],
        "lfw-held-out-sheets": ["portraits.py", data / "lfw", "--held-out", "--sheets"],
        **{f"penn-{n}": ["pedestrians.py", data / "PennFudanPed", "--reid", "--offset", str(n)]
           for n in (0, 5, 2)},
        "davis-headshots": ["full_body.py", davis, "--reid"],
        "davis-body-references": ["full_body.py", davis, "--reid", "--body-references"],
        "davis-holdout": ["full_body.py", davis, "--reid", "--holdout"],
        "davis-motion": ["full_body.py", davis, "--reid", "--motion"],
        **{f"mot17-{n}": ["mot.py", mot / f"MOT17-{n}-FRCNN"] for n in ("02", "04", "09", "11")},
    }


def run(data, output, model_dir=None, only=None):
    jobs = commands(data)
    output.mkdir(exist_ok=True, parents=True)
    env = cpu_environment()
    with TemporaryDirectory(dir=output) as work:
        for name in only or jobs:
            script, *args = jobs[name]
            command = [sys.executable, "-u", HERE / script, *args]
            if model_dir is not None:
                command.extend(["--model-dir", model_dir])
            print(f"Running {name}", file=sys.stderr, flush=True)
            # Keep the previous results intact if inference is interrupted.
            path = Path(work) / f"{name}.csv"
            with path.open("wb") as stream:
                subprocess.run(command, check=True, stdout=stream, env=env)
            path.replace(output / path.name)
    selected = [case for case in BENCHMARKS if not only or case[0].removesuffix("-single") in only]
    return verify(output, selected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="Dataset directory as described in docs/reid-study.md")
    parser.add_argument("-o", "--output", type=Path, default=Path("results"), help="CSV output directory")
    parser.add_argument("--model-dir", type=Path, help="Use an existing SoloCrop model directory")
    parser.add_argument("--only", choices=commands(Path()), nargs="+", help="Run selected datasets only")
    args = parser.parse_args()
    try:
        return 0 if run(args.data, args.output, args.model_dir, args.only) else 1
    except subprocess.CalledProcessError as err:
        print(f"Evaluation failed in {err.cmd[2]} (exit {err.returncode})", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
