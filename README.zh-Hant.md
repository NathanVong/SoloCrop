# SoloCrop

**用同一人的參考照，從整個相簿裁出指定人物。**

[![CI 狀態](https://github.com/NathanVong/SoloCrop/actions/workflows/test.yml/badge.svg)](https://github.com/NathanVong/SoloCrop/actions/workflows/test.yml) · [版本發行](https://github.com/NathanVong/SoloCrop/releases)

[English](README.md) · [繁體中文](README.zh-Hant.md)

[示範](#示範) · [快速開始](#快速開始) · [指令教學](docs/usage.zh-Hant.md) · [透明去背](#透明去背) · [CLI 選項](#cli-選項) · [實測結果](#實測結果)

照片留在你的裝置上。SoloCrop 在 CPU 上執行，支援 Linux、macOS 和 Windows。CLI 訊息先顯示英文，再顯示繁體中文。

## 示範

同一張六人合照，換一張參考照就能裁出另一位人物。下方兩張裁圖均由 CLI 產生。

![同一張六人合照。更換參考照後，動畫顯示圈選的人物和 CLI 儲存的裁圖。](docs/gallery/solocrop-demo.gif)

兩張參考照均取自原圖。人物互相遮擋時，矩形裁圖可能保留旁人的手臂或衣物。照片 2008_002470 來自 PASCAL VOC 2011，收錄於 dlib 的人臉示例。[坐著的人物參考照](docs/gallery/six/left.png) · [站著的人物參考照](docs/gallery/six/standing.png) · [來源及標註](https://github.com/davisking/dlib/tree/a7b38a1f12fda2e99f207d501ff9c8a5d040b90f/examples/faces)

[原圖](docs/gallery/six/album/group.jpg) · [坐著的人物裁圖](docs/gallery/six/left/group.jpg) · [站著的人物裁圖](docs/gallery/six/standing/group.jpg)

## 快速開始

用專案內附的六人合照試跑。先安裝 Git 和 uv，再於終端機逐行執行以下指令。[安裝 uv](https://docs.astral.sh/uv/getting-started/installation/)

```sh
git clone --depth 1 https://github.com/NathanVong/SoloCrop.git
cd SoloCrop
uvx --python 3.12 --from . solocrop docs/gallery/six/album -r docs/gallery/six/left.png -o picks-left
```

開啟 `picks-left/group.jpg` 查看裁圖。使用自己的相片時，將第一個路徑換成相簿目錄，再把 `-r` 後的路徑換成只有一張清楚臉孔的參考照。

- **輸入** · 讀取相簿第一層的 JPEG、PNG 和靜態 WebP，並按 EXIF 資料校正方向。
- **輸出** · 將成功裁切的照片儲存到 `picks-left/`，保留原圖和既有輸出。
- **首次執行** · 下載約 49 MiB 的模型並核對校驗碼。之後可離線使用。

想先用內附照片練習，或學習如何處理自己的相簿？請看逐步教學。[指令教學](docs/usage.zh-Hant.md)

### 用多張參考照

準備同一人的兩至幾張清楚照片，可以包含正面和不同角度。每張參考照應只顯示一個可辨識的臉孔。

```sh
uvx --python 3.12 --from . solocrop "./album" -r "./front.jpg" -r "./angle.jpg" -o "./picks"
```

也可以把參考照放進同一個資料夾，一次指定。

```sh
uvx --python 3.12 --from . solocrop "./album" -r "./reference-photos" -o "./picks"
```

## 透明去背

加上 `--cutout`，SoloCrop 會在辨認目標人物後用 Mask R-CNN 去除背景，並輸出透明 PNG。下圖由六人合照示例產生。前景人物擋住的部分仍會留空。

![只保留六人合照中站著的目標人物，背景透明](docs/gallery/six/cutout/standing.png)

在已啟用的 Python 3.12 環境中，從專案根目錄安裝選用套件。Linux 和 Windows 可先使用 PyTorch 的 CPU 套件來源。macOS 可從第二個安裝區塊開始。

```sh
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

```sh
python -m pip install ".[cutout]"
solocrop docs/gallery/six/album -r docs/gallery/six/standing.png --cutout -o cutouts
```

結果是 `cutouts/group.jpg.png`。初次去背會額外下載約 177 MiB 的 Mask R-CNN 模型，下載後可離線使用。要從自己的相簿裁出同一個人，把該人物的兩張或以上清晰人像放進 `reference-photos/`，再執行下方指令。

```sh
solocrop "./album" -r "./reference-photos" --cutout -o "./cutouts"
```

### 保留場景的合照裁切

將同一人物的兩張清晰單人照放進 `reference-photos/`，把待處理的合照放進 `album/`。安裝上方的 `cutout` 額外套件後執行下列指令。

```sh
solocrop "./album" -r "./reference-photos" --group-crop -o "./picks"
```

打開 `picks/` 裡的 PNG。SoloCrop 會把人物遮罩和身體偵測框合併取景，保留周圍背景，並把偵測到的旁人像素變成透明。人物重疊時可能出現透明缺口；漏偵測的旁人也可能留在圖中。

![六人合照中站立人物的實際輸出](docs/gallery/six/group/standing.png)

### 用臉孔和全身特徵辨認人物

在 `reference-photos/` 放入兩張同一人的清晰臉部近照，並可加上全身照。安裝上方的 `cutout` 選用套件後，使用實測採用的模式裁切相簿。

```sh
solocrop "./album" -r "./reference-photos" --reid -o "./picks"
```

## CLI 選項

| 參數 | 預設 | 用途 |
| --- | --- | --- |
| `folder` | 必填 | 相簿目錄 |
| `-r, --reference` | 必填 | 目標人物的參考照或資料夾，可重複指定 |
| `-o, --output` | `<folder>/solocrop-output` | 輸出目錄 |
| `--padding` | `0.04` | 每邊要求預留的比例 |
| `--threshold` | `0.52` | 臉部距離上限。數值越小越嚴格。 |
| `--reid` | 關閉 | 以臉孔與全身外觀辨認人物，輸出 PNG |
| `--group-crop` | 關閉 | 保留背景，將能分辨的旁人變透明，輸出 PNG |
| `--cutout` | 關閉 | 輸出透明 PNG |
| `--model-dir` | `~/.solocrop/models` | 模型快取目錄 |

## 實測結果

目前 `--reid` 模式的 **13 項驗收全部達到 80%**。下表列出目標在場時成功裁切的次數，以及目標缺席時正確略過的次數。

<!-- benchmark-table:start -->
| 測試組別 | 目標在場時成功裁切 | 目標缺席時正確略過 |
| --- | ---: | ---: |
| DeepFace 合照，兩張參考照 | **4/5（80.0%）** | 5/5（100.0%） |
| face_recognition 合照，兩張參考照 | **4/4（100.0%）** | 4/4（100.0%） |
| Penn-Fudan 開發組 | **34/36（94.4%）** | — |
| Penn-Fudan 第二組 | **45/48（93.8%）** | — |
| Penn-Fudan 新增抽樣組 | **39/46（84.8%）** | — |
| DAVIS 2017，臉部近照 | **31/37（83.8%）** | 27/27（100.0%） |
| DAVIS 2017，另提供全身照 | **32/37（86.5%）** | 23/27（85.2%） |
| DAVIS 2017，獨立序列及全身參考照 | **20/24（83.3%）** | 14/16（87.5%） |
<!-- benchmark-table:end -->

Penn-Fudan 的參考照從待裁原圖擷取。DAVIS 使用其他畫格作參考照，測試案例亦曾用於開發。像素評分要求保留至少 90% 的目標像素，輸出中其他已標註前景像素最多佔 10%，人物框 IoU 至少達 0.50。合照測試檢查取景範圍，以及裁圖是否保留目標臉孔並排除已標註旁人的臉孔。[評分準則與重現指令](docs/reid-study.zh-Hant.md) · [逐例結果](benchmarks/reid/) · [模型比較](docs/model-study.md)

<details>
<summary>資料集版本與驗收指令</summary>

配合上方教學的評測指令，使用以下版本的資料集。

```sh
git clone https://github.com/ageitgey/face_recognition.git face-fixtures
git -C face-fixtures checkout 9f3061aaeed9a8756d2c970f5dfe066617a8281d
git clone https://github.com/swallan/PennFudanPed.git pedestrian-fixtures
git -C pedestrian-fixtures checkout ec1d4583fb436b14e2062587c8b28a5018668a5e
git clone https://github.com/serengil/deepface.git deepface-fixtures
git -C deepface-fixtures checkout 632617bfae55a9cc4d100bfbb9535249954d57a8
```

下載 DAVIS 2017 的 480p 驗證資料。完成重跑後，可以把下方路徑換成自己的結果目錄。[DAVIS 資料集](https://davischallenge.org/davis2017/code.html)

```sh
python benchmarks/check_reid.py benchmarks/reid
```

</details>

---

如果 SoloCrop 幫你省下整理照片的時間，可以在 GitHub 收藏這個專案。[前往 SoloCrop](https://github.com/NathanVong/SoloCrop)
