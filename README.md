# SoloCrop

[English](README.md) · [繁體中文](README.zh-Hant.md)

Crop an album around one person using a single reference portrait. Photos are processed locally on CPU. The CLI shows English first, followed by Traditional Chinese.

## Six people, two target selections

![Original six-person group photo](docs/gallery/six/album/group.jpg)

| Reference | CLI output |
| --- | --- |
| ![Seated person](docs/gallery/six/left.png) | ![Seated person crop](docs/gallery/six/left/group.jpg) |
| ![Standing person](docs/gallery/six/standing.png) | ![Standing person crop](docs/gallery/six/standing/group.jpg) |

Both references are details from the original so you can reproduce target selection. Overlapping arms or clothing can remain in a rectangular crop. Photograph 2008_002470, PASCAL VOC 2011, distributed in dlib’s face examples. [Source and annotations](https://github.com/davisking/dlib/tree/a7b38a1f12fda2e99f207d501ff9c8a5d040b90f/examples/faces)

## Quick start

In the cloned repository, use 64-bit Python 3.12 with compatible dlib-bin and OpenCV wheels.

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

Select a reference with one clear face. SoloCrop scans the top level of the album for JPEG, PNG and static WebP, applies EXIF orientation, and preserves originals and existing outputs. The first run downloads about 49 MiB of checksum-verified models. Later runs can work offline.

| Option | Default | Effect |
| --- | --- | --- |
| `-o, --output` | `album/solocrop-output` | Output directory |
| `--padding` | `0.04` | Margin on each side |
| `--threshold` | `0.52` | Maximum face distance; smaller is stricter |
| `--model-dir` | `~/.solocrop/models` | Model cache |

Reproduce the gallery in an activated environment:

```sh
solocrop docs/gallery/six/album -r docs/gallery/six/left.png -o picks-left
solocrop docs/gallery/six/album -r docs/gallery/six/standing.png -o picks-standing
```

## Models and measured performance

dlib HOG detects faces, five landmarks guide alignment, and dlib ResNet v1 produces 128-dimensional descriptors. MobileNet-SSD detects people at 300 × 300 with a confidence cutoff of 0.45. SoloCrop crops the original resolution.

The original overlap rule skipped every intersecting body box. Trimming horizontal edges to exclude neighbouring faces retained six previously skipped crops (5/13 → 11/13). If the original reference has no match, SoloCrop now retries with the average descriptors of the original and horizontally flipped reference, using the same distance threshold. It preserves original matches and skips ambiguous ones.

| Evaluation | Present | Absent |
| --- | --- | --- |
| Development set, 5 references × 11 photos | 13/13 qualifying crops | 42/42 skipped |
| Crowded scenes, 7 photos with 3–7 labelled faces | 12/39 isolated faces | 7/7 skipped |

The development set uses separate reference photos. A crop must contain the target face centre, exclude other labelled identities’ face centres and have body-box IoU ≥ 0.50. These photos informed development. [Labels](benchmarks/cases.json) · [Results](benchmarks/results.csv)

The crowded-scene test tries every annotated face, including unusable references, plus one absent reference per image. References are cropped from the same photo. Success means only the selected annotated face centre remains. This tests isolation, not cross-photo identity or full-body coverage; its rate is not directly comparable to the development set. [Per-target results](benchmarks/groups.csv)

## Reproduce the tests

```sh
git clone https://github.com/ageitgey/face_recognition.git face-fixtures
git -C face-fixtures checkout 9f3061aaeed9a8756d2c970f5dfe066617a8281d
python benchmarks/evaluate.py face-fixtures
git clone https://github.com/davisking/dlib.git dlib-fixtures
git -C dlib-fixtures checkout a7b38a1f12fda2e99f207d501ff9c8a5d040b90f
python benchmarks/groups.py dlib-fixtures/examples/faces
python -m unittest discover -s tests -v
```
