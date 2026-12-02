# SoloCrop model comparison

[English](#english) · [繁體中文](#繁體中文)

## English

SoloCrop v0.3.0 added the Mask R-CNN pipeline. v0.3.1 adds a YuNet face-detection fallback and refines how the pipeline selects and extends masks. The experiments below describe the earlier model comparison. [Current end-to-end results](../README.md#transparent-cutouts-versus-rectangular-crops)

On the v0.2.0 crowded-photo benchmark, 12 of 39 targets failed. Six could not be separated with a rectangle, three had an ambiguous or missing body box, and three had an unusable reference. The three failures on the 34-photo multi-reference benchmark involved crop geometry or body coverage.

### Drop-in detector experiments

| Pipeline | Crowded face isolation | Penn-Fudan full-body split |
| --- | ---: | ---: |
| v0.2.0, dlib HOG + MobileNet-SSD | 27/39 | 2/48 |
| dlib CNN fallback when HOG detects no face | 28/39 | 3/48 |
| YOLOX-S body detection fallback | 29/39 | 2/48 |
| Conservatively trim an unmatched neighbouring person box, using the existing models | 27/39 | 3/48 |

The dlib CNN fallback used `mmod_human_face_detector.dat`, with a maximum image side of 700 px and one upsample for inputs up to 400 px. YOLOX-S ran at 640 px with a person score threshold of 0.35 and NMS at 0.45. The updated crop rule requires keeping at least 90% of the estimated target box area while excluding the full neighbouring box. It raised the score from 2/4 to 3/4 among the four cases with a usable reference. The overall result includes 44 cases with no usable same-photo reference. This split informed the new rule. [Crowded results](../benchmarks/groups.csv) · [Full-body results](../benchmarks/pedestrians-holdout.csv)

### Person separation when the target is already known

| Diagnostic | Passes on the same 48 pedestrians | Model weights |
| --- | ---: | ---: |
| Tight rectangle from the labelled target mask | 41/48 | — |
| YOLO11n-seg instance masks | 35/48 | 5.9 MiB |
| Mask R-CNN ResNet-50 FPN v2 instance masks | 45/48 | 177.2 MiB |

The two models were scored using the predicted person mask with the highest intersection-over-union with the labelled target. This measures separation with identity supplied by the labels. A pass retains 90% or more of the target pixels, has at most 10% bystander pixels among labelled person pixels, and reaches body-box IoU ≥ 0.50. The sample is every tenth image from the sorted Penn-Fudan filenames, starting at index 5. The rectangle uses the labelled target's exact bounding box. [Per-case diagnostics](../benchmarks/segmentation-study.csv)

Mask R-CNN used TorchVision COCO weights with a minimum image side of 512 px, maximum side of 860 px, and person score threshold of 0.40. YOLO11n-seg used Ultralytics v8.3.0 release weights at 640 px, person class only, a score threshold of 0.40, and masks at original resolution. Mask R-CNN also passed all four cases with usable references when SoloCrop's matched face centre selected the mask. The full study still begins with 48 pedestrians.

The most promising model change is to use instance masks after identity matching for crowded scenes. The result with known identities leaves face matching on small, hidden, and rear-facing subjects unresolved. [Penn-Fudan fixtures](https://github.com/swallan/PennFudanPed/tree/ec1d4583fb436b14e2062587c8b28a5018668a5e) · [Mask R-CNN](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.detection.maskrcnn_resnet50_fpn_v2.html) · [YOLO11](https://docs.ultralytics.com/models/yolo11/)

## 繁體中文

SoloCrop v0.3.0 加入 Mask R-CNN 流程。v0.3.1 加入備用的 YuNet 臉孔偵測，並改善遮罩選擇及邊緣處理。下方保留較早期的模型比較。[最新端到端實測](../README.zh-Hant.md#透明去背與矩形裁切比較)

在 v0.2.0 的密集合照測試中，39 個目標有 12 個失敗。6 個無法用矩形分隔，3 個找不到唯一的人物框，3 個沒有可用參考照。34 張多參考照測試中，3 個未合格案例都涉及裁切範圍或人物保留量。

### 更換偵測模型的實測

| 流程 | 密集合照分隔臉孔 | Penn-Fudan 全身測試 |
| --- | ---: | ---: |
| v0.2.0，dlib HOG + MobileNet-SSD | 27/39 | 2/48 |
| HOG 找不到臉時改用 dlib CNN | 28/39 | 3/48 |
| 原流程略過時用 YOLOX-S 重試 | 29/39 | 2/48 |
| 沿用現有模型，保守地裁去沒有配對臉孔的旁人框 | 27/39 | 3/48 |

dlib CNN 使用 `mmod_human_face_detector.dat`，輸入最長邊上限 700 px，最長邊不超過 400 px 時放大一次。YOLOX-S 使用 640 px 輸入、0.35 的人物分數門檻及 0.45 的 NMS 門檻。已採用的裁切改法會排除整個旁人框，並保留至少 90% 的估算目標人物框面積。有可用參考照的 4 個案例由 2/4 提升至 3/4。整體計入 44 個無法從同一張照片取得可用參考臉的案例。這組照片曾用於調整這次的規則。[密集合照結果](../benchmarks/groups.csv) · [全身測試結果](../benchmarks/pedestrians-holdout.csv)

### 已知目標位置時的人物分割

| 診斷方法 | 同一批 48 位行人的合格數 | 模型權重大小 |
| --- | ---: | ---: |
| 用目標標註遮罩的最小矩形 | 41/48 | — |
| YOLO11n-seg 人物遮罩 | 35/48 | 5.9 MiB |
| Mask R-CNN ResNet-50 FPN v2 人物遮罩 | 45/48 | 177.2 MiB |

兩個模型都以與目標標註遮罩交並比最高的預測人物遮罩來評分。目標身份由標註提供，這部分只衡量分隔能力。合格輸出須保留至少 90% 的目標像素、旁人佔已標註人物像素的比例不超過 10%，且人物框 IoU ≥ 0.50。樣本由 Penn-Fudan 檔名排序後從索引 5 開始每十張取一張。矩形診斷直接使用目標的標註人物框。[逐例診斷結果](../benchmarks/segmentation-study.csv)

Mask R-CNN 使用 TorchVision COCO 權重、512 px 最短邊、860 px 最長邊上限，以及 0.40 的人物分數門檻。YOLO11n-seg 使用 Ultralytics v8.3.0 發行權重、640 px 輸入、僅人物類別、0.40 的分數門檻，並輸出原解析度遮罩。讓 SoloCrop 比對出的臉孔中心選擇 Mask R-CNN 遮罩時，4 個有可用參考照的案例全部通過。完整測試仍以 48 位行人為分母。

最值得測試的模型改動，是先辨認目標，再用人物遮罩分隔密集合照中的人物。已知身份的測試仍留下小臉、遮擋與背影的辨認問題。[Penn-Fudan 資料來源](https://github.com/swallan/PennFudanPed/tree/ec1d4583fb436b14e2062587c8b28a5018668a5e) · [Mask R-CNN](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.detection.maskrcnn_resnet50_fpn_v2.html) · [YOLO11](https://docs.ultralytics.com/models/yolo11/)
