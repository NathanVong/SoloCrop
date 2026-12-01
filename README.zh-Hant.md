# SoloCrop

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

最初只要身體框重疊便略過。改為收窄左右邊界以排除旁人的臉後，多保留了六張裁圖（5/13 → 11/13）。現在若原始參考照無匹配，會用原照和水平翻轉參考照的平均特徵重試，沿用相同距離門檻。原有匹配優先，歧義匹配會略過。

| 測試 | 目標在場 | 目標缺席 |
| --- | --- | --- |
| 開發集，5 位參考人物 × 11 張照片 | 13/13 合格裁圖 | 42/42 略過 |
| 密集合照，7 張各有 3–7 張已標註臉孔的照片 | 12/39 成功單獨保留目標臉孔 | 7/7 略過 |

開發集使用不同照片作參考。合格裁圖須包含目標臉孔中心、排除其他已標註人物的臉孔中心，且人物框交並比 IoU ≥ 0.50。這些照片曾用於開發。[標註](benchmarks/cases.json) · [結果](benchmarks/results.csv)

密集合照測試遍歷每張已標註臉孔，無法使用的參考照也計入分母；每張相片另測一位缺席人物。參考照裁自同一張相。成功代表裁圖只包含所選的已標註臉孔中心。此測試衡量人物分隔，未測量跨照片辨認或全身完整度，成功率不能直接與開發集比較。[逐人物結果](benchmarks/groups.csv)

## 重現測試

```sh
git clone https://github.com/ageitgey/face_recognition.git face-fixtures
git -C face-fixtures checkout 9f3061aaeed9a8756d2c970f5dfe066617a8281d
python benchmarks/evaluate.py face-fixtures
git clone https://github.com/davisking/dlib.git dlib-fixtures
git -C dlib-fixtures checkout a7b38a1f12fda2e99f207d501ff9c8a5d040b90f
python benchmarks/groups.py dlib-fixtures/examples/faces
python -m unittest discover -s tests -v
```
