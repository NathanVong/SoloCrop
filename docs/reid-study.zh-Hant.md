# 臉孔與全身再辨識測試

[English](reid-study.md) · [繁體中文](reid-study.zh-Hant.md)

SoloCrop 用 dlib 臉孔特徵辨認人物；臉孔證據不足時，使用 OSNet x1.0 的 MSMT17 權重比對全身外觀。Mask R-CNN 負責輸出人物遮罩。參考照若是來源照片的裁切片段，亦可透過像素匹配確認人物位置。 [OSNet](https://github.com/KaiyangZhou/deep-person-reid)

13 項驗收全數達到 80%，其中目標缺席時的誤輸出也有獨立門檻。這次開發曾用 DAVIS 序列診斷失敗原因，因此這些分數適用於本文的測試組。

| 測試組別 | 目標在場命中率 | 目標缺席略過率 |
| --- | ---: | ---: |
| 跨照片合照（兩張參考照） | 8/9 (88.9%) | 9/9 (100.0%) |
| Penn-Fudan 開發組 | 34/36 (94.4%) | — |
| Penn-Fudan 第二組 | 45/48 (93.8%) | — |
| Penn-Fudan 新增抽樣組 | 39/46 (84.8%) | — |
| DAVIS 原有臉部參考照 | 31/37 (83.8%) | 27/27 (100.0%) |
| DAVIS 另附全身參考照 | 32/37 (86.5%) | 23/27 (85.2%) |
| DAVIS 獨立序列全身參考照 | 20/24 (83.3%) | 14/16 (87.5%) |

Penn-Fudan 的參考圖來自待裁原圖，因此測到的改善包括同圖裁切確認。DAVIS 的來源畫格與參考畫格分開。合照測試檢查取景範圍和臉孔可見性；Penn-Fudan 與 DAVIS 另要求至少保留 90% 的目標像素、其他前景像素佔標註前景像素最多 10%，並達到 0.50 的人物框 IoU。 [逐例結果](../benchmarks/reid)

在 DAVIS 獨立序列中，另用標註從各模型已產生的遮罩中挑出最佳裁切。Mask R-CNN 有 **13/24** 個案例能找到合格遮罩，YOLO11x-seg 有 **12/24** 個，兩者任選則有 **14/24** 個。這項診斷在已知目標的條件下量度遮罩品質。[Mask R-CNN 診斷](../benchmarks/reid/diagnostics/mask-rcnn.csv) · [YOLO11x-seg 診斷](../benchmarks/reid/diagnostics/yolo11x-seg.csv)

全身外觀比對使用人物遮罩內的顏色，以及原圖、去背景和倒轉裁切的 OSNet 特徵。輸出使用選定的人物遮罩，由置信度較強的其他遮罩排除重疊像素。用標註挑選候選遮罩時，這個方法在獨立序列中有 **18/24** 個合格裁切。本輪曾用這些序列診斷失敗原因。[遮罩競爭診斷](../benchmarks/reid/diagnostics/mask-rcnn-competition.csv)

主要模型未能配對而且有兩張臉部近照時，SFace 會檢查不同旋轉角度，並比對兩張參考照。SoloCrop 也會對擁擠的裁切區域放大重算，合併同一人物的重疊遮罩。這些改動以本文的 DAVIS 測試結果作開發參考。[SFace 模型與授權](https://github.com/opencv/opencv_zoo/tree/48b10fa505aeb51fbd127fc60a5c660040e823b7/models/face_recognition_sface)

## 重現測試

安裝 `.[cutout]`，並使用主 README 所列的資料集版本。DAVIS 獨立序列需要 `breakdance`、`judo`、`loading` 和 `parkour` 的影像與標註。驗收指令逐組檢查 80% 門檻及預期案例數。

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
