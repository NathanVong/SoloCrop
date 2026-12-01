# SoloCrop

English · [繁體中文](README.zh-Hant.md)

Give SoloCrop an album and one reference portrait. It finds the same person in each photo and saves a rectangular crop around their visible body. All photo processing runs locally on CPU. CLI help, progress messages and skip reasons display English first, followed by Traditional Chinese.

## One group photo, two different crops

![Obama and Biden in the same original photograph](docs/gallery/group/input.jpg)

| With an Obama reference | With a Biden reference |
| --- | --- |
| ![CLI crop of the person on the left](docs/gallery/group-obama/input.jpg) | ![CLI crop of the person on the right](docs/gallery/group-biden/input.jpg) |

Both outputs came from the same group photograph using separate reference photos and the default settings. When adjacent body boxes overlap, SoloCrop can trim the horizontal bounds between faces while keeping the detected body's vertical extent. A rectangular crop can still include a neighbour's arm or cut off part of the subject. Overlapping faces or unresolved body assignments can cause a skip. [Source photograph and reference fixtures](https://github.com/ageitgey/face_recognition/tree/9f3061aaeed9a8756d2c970f5dfe066617a8281d/examples)

## Quick start

From the cloned repository, use 64-bit Python 3.12 with a compatible dlib-bin and OpenCV wheel.

**macOS / Linux**

```sh
python3 -m venv .venv
.venv/bin/python -m pip install .
.venv/bin/solocrop "./album" -r "./reference.jpg" -o "./picks"
```

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install .
.\.venv\Scripts\solocrop.exe ".\album" -r ".\reference.jpg" -o ".\picks"
```

Choose a clear reference portrait with one detectable face. SoloCrop scans the top level of the album for JPEG, PNG and static WebP images, applies EXIF orientation, and preserves originals and existing outputs. The first run downloads approximately 49 MiB of checksum-verified models. Subsequent runs can work offline.

| Option | Default | Effect |
| --- | --- | --- |
| `-o, --output` | `album/solocrop-output` | Destination for successful crops |
| `--padding` | `0.04` | Requested margin on each side |
| `--threshold` | `0.52` | Maximum face distance; smaller values are stricter |
| `--model-dir` | `~/.solocrop/models` | Local model cache |

## Models and evaluation

dlib HOG locates faces, five landmarks guide alignment, and dlib ResNet v1 computes 128-dimensional face embeddings. MobileNet-SSD detects bodies at 300 × 300, with a person confidence cutoff of 0.45. SoloCrop maps each accepted box back to the original resolution.

On the fixed development benchmark (five reference identities × eleven photographs), the default settings produced qualifying crops in **11/13 target-present trials (84.6%, previously 5/13)**. All **42/42 target-absent trials** were skipped. Three group photographs contributed two target selections each; all six crops qualified. The remaining two misses failed at face matching.

A qualifying crop contains the labelled target face centre, excludes the other labelled target identities’ face centres, and overlaps the manually labelled body rectangle with IoU ≥ 0.50. This small set informed development; it does not establish performance on new albums or measure head-to-toe completeness. [Per-trial results](benchmarks/results.csv) · [Labels](benchmarks/cases.json)

To reproduce the measurement in the activated environment:

```sh
git clone https://github.com/ageitgey/face_recognition.git face-fixtures
git -C face-fixtures checkout 9f3061aaeed9a8756d2c970f5dfe066617a8281d
python benchmarks/evaluate.py face-fixtures
python -m unittest discover -s tests -v
```

A second, self-contained example uses two public-domain portraits placed side by side. Run it with the bundled reference:

```sh
solocrop docs/gallery/album -r docs/gallery/collins-ref.jpg -o demo-output
```

[Example input](docs/gallery/album/pair.jpg) · [Expected crop](docs/gallery/collins/pair.jpg) · [Portrait credits](README.zh-Hant.md)
