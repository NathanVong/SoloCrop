# How SoloCrop is evaluated

[English](reid-study.md) · [繁體中文](reid-study.zh-Hant.md) · [Project home](../README.md)

## Current results

The [per-trial results](../benchmarks/reid/) use SoloCrop v0.8.0 in `-b` mode with the default face distance of `0.52` and padding of `0.04`. The 650 trials are scored in **23 checks**. Each must reach 80% independently. Scores use the full trial count. Skipping a present target, producing an output for an absent target or failing to load any references counts as a failure.

<!-- benchmark-table:start -->
| Benchmark | Target present · success | Target absent · correct skip |
| --- | ---: | ---: |
| DeepFace groups · 2 portraits | **5/5 (100.0%)** | 5/5 (100.0%) |
| face_recognition groups · 2 portraits | **4/4 (100.0%)** | 4/4 (100.0%) |
| DeepFace groups · 1 portrait | **5/5 (100.0%)** | 5/5 (100.0%) |
| face_recognition groups · 1 portrait | **4/4 (100.0%)** | 4/4 (100.0%) |
| Penn-Fudan · development | **35/36 (97.2%)** | — |
| Penn-Fudan · second split | **47/48 (97.9%)** | — |
| Penn-Fudan · additional split | **42/46 (91.3%)** | — |
| DAVIS · portraits | **34/37 (91.9%)** | 27/27 (100.0%) |
| DAVIS · portraits + body shots | **35/37 (94.6%)** | 27/27 (100.0%) |
| DAVIS · 4 other clips | **22/24 (91.7%)** | 16/16 (100.0%) |
| DAVIS · 17 motion clips | **62/68 (91.2%)** | 68/68 (100.0%) |
| MOT17-02 · street scene | **36/36 (100.0%)** | 32/32 (100.0%) |
| MOT17-09 · second street scene | **56/56 (100.0%)** | 53/56 (94.6%) |
<!-- benchmark-table:end -->

## What the tests measure

### Group photos

The [DeepFace](../benchmarks/multi-reference.json) and [face_recognition](../benchmarks/multi-reference-secondary.json) manifests specify the reference photos, target face centre, other visible face centres and expected crop. We run the same nine group cases with one portrait and again with two. Each test also uses an absent identity. A correct crop keeps the target face centre visible, excludes all annotated bystander centres, covers at least 80% of the target box and has intersection over union (IoU) of at least 0.50 with it.

### Visible-body retention

Penn-Fudan and DAVIS use pixel annotations. A crop must retain at least **90% of the visible target pixels**. Among retained pixels with foreground labels, at most **10%** may belong to other objects. Those labels can include bags. The output box must also have **IoU ≥ 0.50** with the visible target box. Penn-Fudan compares the padded frame, while DAVIS compares the bounds of nontransparent pixels in that frame. Unlabelled background does not count toward foreground contamination.

- **Penn-Fudan** samples every tenth filename from offsets 0, 5 and 2. Each person’s reference is the upper third of their annotated box, enlarged 2×. This measures same-photo matching and framing. It does not establish recognition across photographs. There are no absence trials.\n- **DAVIS portraits** uses two face crops from other frames. The next row repeats these cases with two added body crops. Both use `dance-twirl`, `india` and `lab-coat`.\n- **Four other DAVIS clips** use two body references in `breakdance`, `judo`, `loading` and `parkour`. Both reference and scoring frame numbers are fixed in [full_body.py](../benchmarks/full_body.py).\n- **DAVIS motion** uses 17 training clips, one labelled person per clip. The first and last frames supply two reference crops. The four frames at fifths of the interval are scored. For each absence trial we use the next clip’s reference pair, wrapping at the end.

### Street scenes

[mot.py](../benchmarks/mot.py) selects tracks before inference from the 1080p MOT17-02 and MOT17-09 training sequences. A person needs at least 60 eligible frames. Each eligible pedestrian box is wholly inside the image with width ≥ 48 px, height ≥ 180 px and labelled visibility ≥ 80%. We use the first and last eligible boxes for references, then four evenly spaced interior samples for scoring. Negatives are sampled more than 15 frames before or after the full valid track when enough frames exist.

MOT17-02 contains nine eligible tracks and MOT17-09 contains fourteen. The nontransparent crop bounds must overlap the target box with **IoU ≥ 0.50** and score higher than every other valid pedestrian box in the frame. The annotations measure location, so this test cannot establish how much of another person was removed.

## How matching works

1. SoloCrop checks whether a reference is a unique crop of the source image. Tiny crops require exact pixel reconstruction. This shortcut contributes to the Penn-Fudan results.\n2. dlib and YuNet locate faces. dlib descriptors compare the face with the references. When two close-up references are available, an additional SFace pass can check rotated faces after a missed match.\n3. Mask R-CNN ResNet-50 FPN v2 supplies person masks. OSNet x1.0 compares the original body, masked body and a rotated view. Foreground colour distributions for three horizontal bands help distinguish similar outfits. A weak match may need geometrically consistent SIFT details.\n4. Overlapping masks trigger a mirrored view when the conflict is substantial. A second view must preserve the combined foreground and substantially reduce the conflict. For wide or fragmented poses, a rotated pass can recover limbs when a unique mask agrees.

The model weights are unchanged in this release. [OSNet x1.0](https://github.com/KaiyangZhou/deep-person-reid) was trained on MSMT17 and runs on the CPU through ONNX Runtime. See the pinned [model downloads](../src/solocrop/models.py), [segmentation model](../src/solocrop/segmentation.py), [OSNet model](../src/solocrop/reid.py) and [SFace model](../src/solocrop/sface.py).

## Limits

These are regression tests. The same people and frames appear in several rows, so a pooled percentage would overstate the diversity of the sample. The group cases are small. Video frames often share lighting, background and clothing. Several sets were used to develop the matching rules. An outfit change, a crowded foreground or an obscured face can lead to a miss or a wrong match. Use `-R` to check the outputs.

On the 68 motion trials with a target, two matches were skipped and four crops missed a retention, contamination or overlap threshold. On MOT17-09, three of the 56 absence trials produced a crop. See the [motion failures](../benchmarks/reid/davis-motion.csv) and [street results](../benchmarks/reid/mot17-09.csv).

## Reproduce the results

### 1. Check the published scores

From the root of the checked-out project, use Python 3.12 to check the committed CSVs. This step runs without model downloads. It validates trial counts, duplicate keys and the threshold for each rate. The documentation check compares both languages with the results.

```sh
python benchmarks/check_reid.py benchmarks/reid
python benchmarks/check_readme.py
```

### 2. Set up the CPU environment

To run inference again, install [uv](https://docs.astral.sh/uv/getting-started/installation/) and run these commands from the project root. The benchmark scripts load pretrained weights on demand. Use the tagged release for the version being compared.

```sh
uv venv --python 3.12
uv pip install --torch-backend cpu ".[cutout]"
```

The published CPU run used Linux x86-64, Python 3.12.14, dlib-bin 20.0.1.post1, OpenCV 4.14.0.94, Pillow 12.3.0, NumPy 2.5.4, PyTorch 2.15.0+cpu, TorchVision 0.29.2+cpu and ONNX Runtime 1.32.0. A different runtime can change borderline detections. The runner uses one CPU thread per library for repeatability.

### 3. Prepare the fixtures

Use a fresh `fixtures/` directory. The group-photo scripts check the Git revisions before scoring. Keep the `.git` directories in those checkouts.

```sh
git clone https://github.com/serengil/deepface.git fixtures/deepface
git -C fixtures/deepface checkout 632617bfae55a9cc4d100bfbb9535249954d57a8
git clone https://github.com/ageitgey/face_recognition.git fixtures/face_recognition
git -C fixtures/face_recognition checkout 9f3061aaeed9a8756d2c970f5dfe066617a8281d
git clone https://github.com/swallan/PennFudanPed.git fixtures/PennFudanPed
git -C fixtures/PennFudanPed checkout ec1d4583fb436b14e2062587c8b28a5018668a5e
```

Download the [DAVIS 2017 train and validation sets at 480p](https://davischallenge.org/davis2017/code.html) and the [MOT17 training set](https://motchallenge.net/data/MOT17/). Use the original annotations. Observe each dataset’s terms. Only the trial records are included in `benchmarks/reid/`.

```text
fixtures/
├── deepface/
├── face_recognition/
├── PennFudanPed/
│   ├── PNGImages/
│   └── PedMasks/
├── DAVIS/
│   ├── JPEGImages/480p/
│   └── Annotations/480p/
└── MOT17/train/
    ├── MOT17-02-FRCNN/
    │   ├── img1/
    │   └── gt/gt.txt
    └── MOT17-09-FRCNN/
        ├── img1/
        └── gt/gt.txt
```

For the published run, we used this [validation split](https://github.com/sangwon0202/DAVIS2017_validation/tree/21a916ffe2400e5b38574fcf308e69ba9a367bca/DAVIS_VAL) for the first three DAVIS rows. The motion run used `DAVIS/Train` and `DAVIS/Train_Annotated` from this [pinned copy of the training split](https://github.com/bhavyaajani/DAVIS2017/tree/6f1fa551ae141a9b9cef9e8beb4feef3a6a61d17). The street tests use [MOT17-02](https://github.com/bhoomi273/MOT17-Tracking-Project/tree/5f2d8e76c24b389c0883929052c15d55c76469eb/data/MOT17/train/MOT17-02-FRCNN), [MOT17-09 images](https://github.com/SlimaneBouss/MOT17/tree/61307be92423e6c1b69152adae1c2eeb5ae16f9e/MOT17/train/MOT17-09-FRCNN/img1) and [MOT17-09 annotations](https://github.com/mive93/tkMetrics/blob/2668d45d1b0a49bf3d9091bb776aada63de46ba0/data/gt/MOT17-09-FRCNN/gt/gt.txt).

### 4. Run inference and score the outputs

Run the complete suite with the CPU setup above. Each successful evaluation replaces its CSV in the chosen output directory. Use a different directory to keep results from multiple runs.

```sh
uv run --no-sync python benchmarks/run_reid.py fixtures -o results
```

For a smaller run, select only the two group-photo sets. A partial run checks only the requested sets. Continuous integration verifies the committed scores and runs the bundled gallery tests. Full inference on the external datasets is a separate step.

```sh
uv run --no-sync python benchmarks/run_reid.py fixtures -o groups --only deepface face-recognition
```

### 5. Check the complete photo albums

For a broader album check, remove the bystander filter. The two manifests cover **41 person–photo pairs in 39 photos**, including the nine group cases above. With one reference and again with two, the [DeepFace run](../benchmarks/reid/diagnostics/deepface-all.csv) produced 34/34 qualifying crops and 34/34 correct skips. The [face_recognition run](../benchmarks/reid/diagnostics/face-recognition-all.csv) produced 7/7 qualifying crops and 7/7 correct skips under both settings. The reference files differ from the photos being scored. The 32 additional cases have no annotated bystander faces. These overlapping results are reported separately from the 23 checks.

```sh
uv run --no-sync python benchmarks/multi_reference.py fixtures/deepface --reid > results/deepface-all.csv
uv run --no-sync python benchmarks/multi_reference.py fixtures/face_recognition --reid --cases benchmarks/multi-reference-secondary.json > results/face-recognition-all.csv
```
