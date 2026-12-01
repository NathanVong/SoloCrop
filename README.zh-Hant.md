# SoloCrop

[![CI](https://github.com/NathanVong/SoloCrop/actions/workflows/test.yml/badge.svg)](https://github.com/NathanVong/SoloCrop/actions/workflows/test.yml)

[English](README.md) · [繁體中文](README.zh-Hant.md)

提供一張單人參考照，即可從整個相簿裁出同一人。照片在本機 CPU 上處理。CLI 先顯示英文，再顯示繁體中文。

## 六人合照，兩種人物選擇

![六人合照原圖](docs/gallery/six/album/group.jpg)

| 參考照 | CLI 輸出 |
| --- | --- |
| ![坐著的人](docs/gallery/six/left.png) | ![坐著的人的裁圖](docs/gallery/six/left/group.jpg) |
| ![站著的人](docs/gallery/six/standing.png) | ![站著的人的裁圖](docs/gallery/six/standing/group.jpg) |

兩張參考照都取自原圖，方便重現人物選擇。矩形裁圖仍可能保留旁人的手臂或衣物。照片 2008_002470 來自 PASCAL VOC 2011，收錄於 dlib 的人臉示例。[來源及標註](https://github.com/davisking/dlib/tree/a7b38a1f12fda2e99f207d501ff9c8a5d040b90f/examples/faces)

## 快速開始

若已安裝 uv，一行即可從 GitHub 執行 CLI：

```sh
uvx --python 3.12 --from git+https://github.com/NathanVong/SoloCrop.git solocrop ./album -r ./reference.jpg -o ./picks
```

在已下載的專案目錄內使用 64 位元 Python 3.12，並確認平台有相容的 dlib-bin 與 OpenCV wheel 套件。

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

參考照須有一張清楚的臉孔。SoloCrop 掃描相簿第一層的 JPEG、PNG 和靜態 WebP，校正 EXIF 方向，保留原圖和既有輸出。首次執行會下載約 49 MiB 模型並核對校驗碼，之後可離線使用。

| 選項 | 預設 | 用途 |
| --- | --- | --- |
| `-o, --output` | `album/solocrop-output` | 輸出目錄 |
| `--padding` | `0.04` | 每邊的留白比例 |
| `--threshold` | `0.52` | 臉部距離上限，越小越嚴格 |
| `--model-dir` | `~/.solocrop/models` | 模型快取目錄 |

啟用虛擬環境後，可重現以上示例：

```sh
solocrop docs/gallery/six/album -r docs/gallery/six/left.png -o picks-left
solocrop docs/gallery/six/album -r docs/gallery/six/standing.png -o picks-standing
```

## 模型與實測表現

dlib HOG 偵測臉孔，以五點地標對齊，再由 dlib ResNet v1 產生 128 維特徵。MobileNet-SSD 以 300 × 300 解析度偵測人物，信心門檻為 0.45。SoloCrop 在原圖解析度上裁切。

密集合照中，SoloCrop 會比較臉孔與各人物框上半部的位置，只在臉孔與身體框互相明確對應時解決歧義。前後排可沿垂直方向分隔；若裁圖保留的人物框高度少於 80%，便略過。多張臉符合距離門檻時，最佳匹配必須夠接近參考照，且領先次佳匹配至少 0.10。若全圖找不到匹配，工具會放大人物框上半部再找一次小臉。

| 測試 | 目標在場 | 目標缺席 |
| --- | --- | --- |
| 開發集，5 位參考人物 × 11 張照片 | 13/13 合格裁圖 | 42/42 略過 |
| 密集合照，7 張各有 3–7 張已標註臉孔的照片 | 22/39 成功單獨保留目標臉孔（前版為 12/39） | 7/7 略過 |

開發集使用不同照片作參考。合格裁圖須包含目標臉孔中心、排除其他已標註人物的臉孔中心，且人物框交並比 IoU ≥ 0.50。這些照片曾用於開發。[標註](benchmarks/cases.json) · [結果](benchmarks/results.csv)

密集合照測試遍歷每張已標註臉孔，無法使用的參考照也計入分母；每張相片另測一位缺席人物。參考照裁自同一張相。成功代表裁圖只包含所選的已標註臉孔中心。此測試衡量人物分隔，未測量跨照片辨認或全身完整度，成功率不能直接與開發集比較。[逐人物結果](benchmarks/groups.csv)

## 全身保留測試

Penn-Fudan 的人物遮罩可用來核對實際保留的像素。合格裁圖須保留至少 90% 的目標人物像素、裁圖內其他已標註人物佔人物像素的比例不超過 10%，且人物框 IoU 至少為 0.50。從依檔名排序的 170 張照片中每十張取一張，並使用標註人物框上方三分之一作為同圖參考。保留集使用不同照片，在演算法定案後才評分。

| 樣本 | 可用參考 | 合格輸出 |
| --- | --- | --- |
| 開發樣本，17 張相片 | 10/36 位行人 | 5/10（前版 2/10） |
| 保留集，17 張相片 | 4/48 位行人 | 2/4 |

保留集的 48 位行人中，44 位無法從相片取得可用的正面參考臉。若把他們也計入分母，整體為 2/48。這組測試只評估照片中可見的人物部分。[開發結果](benchmarks/pedestrians-dev.csv) · [保留集結果](benchmarks/pedestrians-holdout.csv)

## 重現測試

```sh
git clone https://github.com/ageitgey/face_recognition.git face-fixtures
git -C face-fixtures checkout 9f3061aaeed9a8756d2c970f5dfe066617a8281d
python benchmarks/evaluate.py face-fixtures
git clone https://github.com/davisking/dlib.git dlib-fixtures
git -C dlib-fixtures checkout a7b38a1f12fda2e99f207d501ff9c8a5d040b90f
python benchmarks/groups.py dlib-fixtures/examples/faces
git clone https://github.com/swallan/PennFudanPed.git pedestrian-fixtures
git -C pedestrian-fixtures checkout ec1d4583fb436b14e2062587c8b28a5018668a5e
python benchmarks/pedestrians.py pedestrian-fixtures
python benchmarks/pedestrians.py pedestrian-fixtures --offset 5
python -m unittest discover -s tests -v
python tests/gallery_smoke.py
```
