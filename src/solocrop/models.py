"""Fetch fixed model revisions into a user cache. Only model GETs use the network."""
import bz2
from contextlib import nullcontext
import hashlib
import os
from pathlib import Path
import sys
import tempfile
from urllib.request import urlopen

DLIB = "https://raw.githubusercontent.com/davisking/dlib-models/fd81b6308a6a73d4ce08859eb2f4b628a21e27a2/"
SSD = "https://raw.githubusercontent.com/chuanqi305/MobileNet-SSD/bb17b6c3eef36d80be441ae8e5339be66e8e3b7a/"
FACE_FILES = (
    (DLIB, "shape_predictor_5_face_landmarks.dat.bz2", "c4b1e9804792707d3a405c2c16a80a20269e6675021f64a41d30fffafbc41888"),
    (DLIB, "dlib_face_recognition_resnet_model_v1.dat.bz2", "55533b28a95800a551ba546ba62fe69625c7e95a7061c338adffead08719da30"),
)
BODY_FILES = (
    (SSD, "deploy.prototxt", "2d180f723b3109e21f8287f6b3c691390d07b60eed998327cd3259ffa0e50608"),
    (SSD, "mobilenet_iter_73000.caffemodel", "52eed8be80522c152a17fb56740de705b79881bde1a167e0e747310523685fc7"),
)


def ensure_model(directory: Path, base: str, name: str, expected: str) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name.removesuffix(".bz2")
    if path.is_file():
        digest = hashlib.sha256()
        with path.open("rb") as cached:
            while chunk := cached.read(1024 * 1024):
                digest.update(chunk)
        if digest.hexdigest() == expected:
            return path

    with tempfile.NamedTemporaryFile(dir=directory, delete=False) as out:
        temp = Path(out.name)
    try:
        print(f"Downloading model / 正在下載模型 {name}", file=sys.stderr, flush=True)
        digest = hashlib.sha256()
        with urlopen(base + name, timeout=60) as response, temp.open("wb") as out:
            reader = bz2.BZ2File(response) if name.endswith(".bz2") else nullcontext(response)
            with reader as stream:
                while chunk := stream.read(1024 * 1024):
                    out.write(chunk)
                    digest.update(chunk)
        if digest.hexdigest() != expected:
            raise ValueError(f"Model checksum failed / 模型校驗失敗：{name}")
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)
    return path


def prepare(directory: Path, *, include_body=True):
    files = FACE_FILES + BODY_FILES if include_body else FACE_FILES
    return [str(ensure_model(directory, *file)) for file in files]
