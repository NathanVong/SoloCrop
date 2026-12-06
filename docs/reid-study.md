# Face and whole-body re-identification evaluation

[English](reid-study.md) · [繁體中文](reid-study.zh-Hant.md)

SoloCrop uses dlib face features for identity and falls back to body appearance with OSNet x1.0 weights trained on MSMT17. Mask R-CNN produces the person masks. A reference cropped from the source photo can also be verified by matching its pixels. [OSNet](https://github.com/KaiyangZhou/deep-person-reid)

All 13 acceptance checks meet the 80% threshold, including separate checks for false outputs when the target is absent. The DAVIS sequences were used to diagnose and develop the changes. The scores therefore describe this benchmark suite.

| Benchmark | Present target passed | Absent target skipped |
| --- | ---: | ---: |
| Cross-photo groups, two references | 8/9 (88.9%) | 9/9 (100.0%) |
| Penn-Fudan development | 34/36 (94.4%) | — |
| Penn-Fudan second split | 45/48 (93.8%) | — |
| Penn-Fudan additional split | 39/46 (84.8%) | — |
| DAVIS original face portraits | 31/37 (83.8%) | 27/27 (100.0%) |
| DAVIS with additional body portraits | 32/37 (86.5%) | 23/27 (85.2%) |
| DAVIS separate sequences, body portraits | 20/24 (83.3%) | 14/16 (87.5%) |

Penn-Fudan references come from the photo being cropped, so that improvement includes same-photo verification. The DAVIS reference and scoring frames differ. The group test measures framing and face visibility. Penn-Fudan and DAVIS require at least 90% target pixel retention, at most 10% bystander pixels among labelled foreground pixels, and body-box IoU of at least 0.50. [Per-trial results](../benchmarks/reid)

On the separate DAVIS sequences, a diagnostic used the annotations to select the best crop among masks already produced by each model. Mask R-CNN had a qualifying candidate on **13/24** trials, YOLO11x-seg on **12/24**, and either model on **14/24**. This measures mask coverage with the target supplied. [Mask R-CNN diagnostic](../benchmarks/reid/diagnostics/mask-rcnn.csv) · [YOLO11x-seg diagnostic](../benchmarks/reid/diagnostics/yolo11x-seg.csv)

The body-appearance path compares foreground colors and OSNet descriptors from original, masked and upside-down crops. The output uses the selected person mask, with stronger overlapping masks removing contested pixels. With annotations selecting candidates, this mask competition produced a qualifying crop on **18/24** of the separate-sequence trials. These sequences were used to diagnose failures during this round. [Mask competition diagnostic](../benchmarks/reid/diagnostics/mask-rcnn-competition.csv)

When the primary match fails and two close-up portraits are available, SFace checks multiple rotations and compares the candidate against both portraits. SoloCrop also re-segments crowded crops at a closer scale and combines masks that agree on the same person. These changes were developed against the DAVIS results below. [SFace model and license](https://github.com/opencv/opencv_zoo/tree/48b10fa505aeb51fbd127fc60a5c660040e823b7/models/face_recognition_sface)

## Reproduce the tests

Install `.[cutout]` and use the dataset revisions listed in the main README. The independent DAVIS evaluation requires frames and annotations for `breakdance`, `judo`, `loading` and `parkour`. The acceptance script checks the 80% threshold and expected trial count for each group.

```sh
mkdir -p results
python benchmarks/multi_reference.py DEEPFACE --reid --with-bystanders > results/deepface.csv
python benchmarks/multi_reference.py FACE_RECOGNITION --reid --with-bystanders --cases benchmarks/multi-reference-secondary.json > results/face-recognition.csv
python benchmarks/pedestrians.py PENN_FUDAN --reid --offset 0 > results/penn-0.csv
python benchmarks/pedestrians.py PENN_FUDAN --reid --offset 2 > results/penn-2.csv
python benchmarks/pedestrians.py PENN_FUDAN --reid --offset 5 > results/penn-5.csv
python benchmarks/full_body.py DAVIS --reid > results/davis-headshots.csv
python benchmarks/full_body.py DAVIS --reid --body-references > results/davis-body-references.csv
python benchmarks/full_body.py DAVIS --reid --holdout > results/davis-holdout.csv
python benchmarks/reid_mask_oracle.py DAVIS > results/mask-rcnn-competition.csv
python benchmarks/check_reid.py results
```
