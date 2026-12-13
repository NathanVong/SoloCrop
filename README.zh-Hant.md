# SoloCrop

**用同一人的參考照，從整個相簿裁出指定人物。**

[![CI 狀態](https://github.com/NathanVong/SoloCrop/actions/workflows/test.yml/badge.svg)](https://github.com/NathanVong/SoloCrop/actions/workflows/test.yml) · [版本發行](https://github.com/NathanVong/SoloCrop/releases)

[English](README.md) · [繁體中文](README.zh-Hant.md)

[示範](#示範) · [快速開始](#快速開始) · [指令教學](docs/usage.zh-Hant.md) · [透明去背](#透明去背) · [CLI 選項](#cli-選項) · [實測結果](#實測結果)

照片留在你的裝置上。SoloCrop 在 CPU 上執行，支援 Linux、macOS 和 Windows。CLI 訊息先顯示英文，再顯示繁體中文。

**[SoloCrop v0.7.0](https://github.com/NathanVong/SoloCrop/releases/tag/v0.7.0)** · 用 `--review` 並排核對原圖與裁圖，快速找出略過和出錯的相片。 [核對整批相片](#核對整批相片)

## 示範

同一張六人合照，換一張參考照就能裁出另一位人物。下方兩張裁圖均由 CLI 產生。

![同一張六人合照。更換參考照後，動畫顯示圈選的人物和 CLI 儲存的裁圖。](docs/gallery/solocrop-demo.gif)

兩張參考照均取自原圖。人物互相遮擋時，矩形裁圖可能保留旁人的手臂或衣物。照片 2008_002470 來自 PASCAL VOC 2011，收錄於 dlib 的人臉示例。[坐著的人物參考照](docs/gallery/six/left.png) · [站著的人物參考照](docs/gallery/six/standing.png) · [來源及標註](https://github.com/davisking/dlib/tree/a7b38a1f12fda2e99f207d501ff9c8a5d040b90f/examples/faces)

[原圖](docs/gallery/six/album/group.jpg) · [坐著的人物裁圖](docs/gallery/six/left/group.jpg) · [站著的人物裁圖](docs/gallery/six/standing/group.jpg)

## 快速開始

安裝最新版 uv 後，把以下指令貼到終端機或 PowerShell。uv 會準備 Python，並從 Release 安裝包執行示例。[安裝 uv](https://docs.astral.sh/uv/getting-started/installation/)

```sh
uvx --python 3.12 --from "https://github.com/NathanVong/SoloCrop/releases/download/v0.7.0/solocrop_cli-0.7.0-py3-none-any.whl" solocrop --demo --review
```

在目前的資料夾開啟 `solocrop-demo/group.jpg`，即可看到從六人合照裁出的坐姿人物。SoloCrop 會列出正在下載的模型並核對校驗碼。示例首次執行會下載約 49 MiB 的模型。

### 裁切自己的相簿

將待處理相片放進 `album/`，把同一人的兩張清晰人像放進 `reference-photos/`。如有同一場活動的全身照，也可一併加入。以下指令使用實測中的臉孔和全身外觀比對模式，並自動安裝所需的 CPU 套件。

```sh
uvx --python 3.12 --torch-backend cpu --from "https://github.com/NathanVong/SoloCrop/releases/download/v0.7.0/solocrop_cli-0.7.0-py3-none-any.whl[cutout]" solocrop "./album" -r "./reference-photos" --reid --review -o "./picks"
```

SoloCrop 讀取 `album/` 第一層的 JPEG、PNG 和靜態 WebP，將比對成功的結果存為 PNG 到 `picks/`，並保留原圖和既有輸出。首次執行會下載 CPU 套件及額外模型。`[cutout]` 模式使用的套件支援 Linux x64／ARM64、Windows x64 及 Apple 晶片的 macOS。Intel Mac 可使用示例中的基本臉孔裁切模式。[指令教學](docs/usage.zh-Hant.md)

## 核對整批相片

試跑示例後，開啟 `solocrop-demo/review.html`。處理自己的相簿後，開啟 `picks/review.html` 並排比較原圖和裁圖。取消勾選「已輸出」即可集中查看略過和出錯的相片及原因。點擊圖片可開啟原尺寸檔案。頁面包含本機絕對路徑，移動相片後連結可能失效。再次執行會另存為 `review-2.html` 等新檔。

## 透明去背

加上 `--cutout`，SoloCrop 會在辨認目標人物後用 Mask R-CNN 去除背景，並輸出透明 PNG。下圖由六人合照示例產生。前景人物擋住的部分仍會留空。

![只保留六人合照中站著的目標人物，背景透明](docs/gallery/six/cutout/standing.png)

要在日後直接使用較短的 `solocrop` 指令，請安裝工具及 CPU 套件。如果終端機找不到 `solocrop`，執行 `uv tool update-shell` 後重新開啟終端機。[安裝步驟](docs/usage.zh-Hant.md#準備終端機)

```sh
uv tool install --python 3.12 --torch-backend cpu "https://github.com/NathanVong/SoloCrop/releases/download/v0.7.0/solocrop_cli-0.7.0-py3-none-any.whl[cutout]"
```

```sh
solocrop --demo --cutout -o demo-cutout
```

坐姿人物的去背輸出會儲存在 `demo-cutout/group.jpg.png`。初次去背會額外下載約 177 MiB 的 Mask R-CNN 模型，下載後可離線使用。要從自己的相簿裁出同一個人，把該人物的兩張或以上清晰人像放進 `reference-photos/`，再執行下方指令。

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
| `folder` | 處理自己的相片時必填 | 相簿目錄 |
| `-r, --reference` | 處理自己的相片時必填 | 目標人物的參考照或資料夾，可重複指定 |
| `--review` | 關閉 | 在輸出資料夾建立本機 HTML 核對頁 |
| `--demo` | 關閉 | 裁切工具內附的六人合照 |
| `-o, --output` | `<folder>/solocrop-output` 或 `./solocrop-demo` | 輸出目錄 |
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

如果 SoloCrop 幫你省下整理照片的時間，可以在 GitHub 收藏這個專案。
