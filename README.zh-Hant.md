# SoloCrop

**用同一人的參考照，從整個相簿裁出指定人物。**

[![CI 狀態](https://github.com/NathanVong/SoloCrop/actions/workflows/test.yml/badge.svg)](https://github.com/NathanVong/SoloCrop/actions/workflows/test.yml) · [版本發行](https://github.com/NathanVong/SoloCrop/releases)

[English](README.md) · [繁體中文](README.zh-Hant.md)

[示範](#示範) · [快速開始](#快速開始) · [指令教學](docs/usage.zh-Hant.md) · [透明去背](#透明去背) · [CLI 選項](#cli-選項) · [實測結果](#實測結果)

照片留在你的裝置上。SoloCrop 在 CPU 上執行，支援 Linux、macOS 和 Windows。CLI 訊息先顯示英文，再顯示繁體中文。

**[SoloCrop v0.9.0](https://github.com/NathanVong/SoloCrop/releases/tag/v0.9.0)** · 用 `solocrop -dR` 試用示範。新版可用 `-s` 掃描子資料夾，並改進 `-b` 在擁擠場景中的人物比對。

## 示範

同一張六人合照，換一張參考照就能裁出另一位人物。下方兩張裁圖均由 CLI 產生。

![同一張六人合照。更換參考照後，動畫顯示圈選的人物和 CLI 儲存的裁圖。](docs/gallery/solocrop-demo.gif)

兩張參考照均取自原圖。人物互相遮擋時，矩形裁圖可能保留旁人的手臂或衣物。照片 2008_002470 來自 PASCAL VOC 2011，收錄於 dlib 的人臉示例。[坐著的人物參考照](docs/gallery/six/left.png) · [站著的人物參考照](docs/gallery/six/standing.png) · [來源及標註](https://github.com/davisking/dlib/tree/a7b38a1f12fda2e99f207d501ff9c8a5d040b90f/examples/faces)

[原圖](docs/gallery/six/album/group.jpg) · [坐著的人物裁圖](docs/gallery/six/left/group.jpg) · [站著的人物裁圖](docs/gallery/six/standing/group.jpg)

## 快速開始

### 1. 安裝一次

[安裝 uv](https://docs.astral.sh/uv/getting-started/installation/)，然後在終端機或 PowerShell 執行以下指令。完整版支援在 Linux x64/ARM64、Windows x64 和 Apple 晶片 Mac 上以 CPU 進行臉孔及全身比對。Intel Mac 用戶或只需臉孔比對的用戶可選擇較小的[基本版](docs/usage.zh-Hant.md#基本版安裝)。

```sh
uv tool install --python 3.12 --torch-backend cpu "https://github.com/NathanVong/SoloCrop/releases/download/v0.9.0/solocrop_cli-0.9.0-py3-none-any.whl[cutout]"
```

如果系統找不到 `solocrop`，請執行 `uv tool update-shell`，再重新開啟終端機。

### 2. 試用內附相片

```sh
solocrop -dR
```

開啟 `solocrop-demo/review.html`，並排比較六人合照和坐著的人物裁圖。首次執行會下載並驗證約 49 MiB 的模型，之後會重用本機快取。

### 3. 裁切自己的相簿

把待裁相片放入 `album/`，再把**同一人**的兩張清晰臉部近照放入 `refs/`。如有同一活動的全身照，可再加入一至兩張。在這兩個資料夾的上層目錄執行以下指令。

```sh
solocrop -i album -r refs -bR -o picks
```

`-b` 結合臉孔和全身比對，`-R` 產生本機核對頁。SoloCrop 讀取 `album/` 第一層的 JPEG、PNG 和靜態 WebP 檔案，將配對成功的 PNG 裁圖儲存到 `picks/`，保留原圖及已有的輸出檔。首次使用 `-b` 會下載額外模型。[更多範例](docs/usage.zh-Hant.md)

相片按日期或活動分在不同資料夾時，用 `solocrop -i album -r refs -bsR -o picks`。`album/day-1/001.jpg` 和 `album/day-2/001.jpg` 的裁圖會分開儲存。

<details>
<summary>查看使用兩張參考照處理三張相片的實例</summary>

同一條指令在[近照](https://raw.githubusercontent.com/ageitgey/face_recognition/9f3061aaeed9a8756d2c970f5dfe066617a8281d/examples/knn_examples/test/obama1.jpg)和[合照](https://raw.githubusercontent.com/ageitgey/face_recognition/9f3061aaeed9a8756d2c970f5dfe066617a8281d/examples/knn_examples/test/obama_and_biden.jpg)中找出同一人，並略過目標缺席的六人示範照。[用相同檔案試跑](docs/usage.zh-Hant.md#用同一條指令試跑三張相片)

| 近照 | 合照 |
| :---: | :---: |
| <img src="docs/gallery/cross-photo/portrait.png" alt="另一張近照的裁圖" width="400"> | <img src="docs/gallery/cross-photo/group.png" alt="保留舉高的手臂並遮去旁人的裁圖" width="220"> |

以上均為程式直接輸出的 PNG。第二張裁圖中，腰旁仍可見另一人的手。

</details>

## 核對整批相片

開啟 `picks/review.html`，取消勾選「**已輸出**」和「**現有輸出**」，即可集中查看略過和出錯的相片。點選相片可以原尺寸瀏覽。報告使用本機絕對路徑，移動檔案後連結可能失效。重複執行會依次建立 `review-2.html`、`review-3.html` 等檔案。

再次執行時，核對頁會把已有的裁圖標為「現有輸出」。如果所有輸出檔都已存在，SoloCrop 會略過模型載入。程式會標示空檔，按路徑辨認已有裁圖，不會重新比對人物。更換目標人物或裁切設定時，請用 `-o` 選擇新的輸出資料夾。

## 裁切模式

每次執行只選一種模式。比較不同設定時，請使用新的輸出資料夾。所有模式都會盡量保留人物可見的部分，無法還原被遮擋的肢體。

| 目的 | 指令 | 輸出 |
| --- | --- | --- |
| 快速臉孔比對 | `solocrop -i album -r refs` | 沿用原圖格式的矩形裁圖 |
| 臉孔和全身比對 | `solocrop -i album -r refs -b` | PNG，僅靠全身外觀配對時背景透明 |
| 保留場景 | `solocrop -i album -r refs -g` | 遮去已偵測旁人的 PNG |
| 移除背景 | `solocrop -i album -r refs -c` | 指定人物的透明背景 PNG |

<details>
<summary>SoloCrop 使用哪些模型？</summary>

`-b` 模式使用 dlib 和 YuNet 偵測臉孔。SoloCrop 會比對 dlib 臉孔特徵，遇到難辨認的角度時可用 SFace 重試。Mask R-CNN 負責分開不同人物，臉孔不清晰時可用 OSNet x1.0 比對全身外觀。如需靠全身外觀配對，請加入一張穿著相同衣服的全身參考照。[配對流程](docs/reid-study.zh-Hant.md#配對流程)

在單執行緒 CPU 測試中，處理教學的三張相片，基本模式需要 11.19 秒，`-b` 模式需要 40.54 秒。兩者都包括啟動及產生核對頁的時間。[速度測試](docs/reid-study.zh-Hant.md#6-量度整個指令所需時間)

</details>

### 透明去背

試用 `solocrop -dc -o demo-cutout`。Mask R-CNN 會移除背景並儲存 `demo-cutout/group.jpg.png`。首次使用會下載約 177 MiB 的分割模型權重。

### 多人合照

使用 `-g` 配合清晰臉部近照即可保留周圍場景。人物重疊處可能留下透明空隙，漏偵測時也可能保留旁人的部分身體。下方兩張裁圖均選取示範合照中站著的人物。

| `-c` · 透明去背 | `-g` · 保留場景 |
| :---: | :---: |
| ![透明背景的站立人物](docs/gallery/six/cutout/standing.png) | ![保留場景的站立人物](docs/gallery/six/group/standing.png) |

## CLI 選項

輸入 `solocrop` 或 `solocrop -h` 查看說明。開關選項可合併使用，例如 `-bR`。舊指令如 `solocrop album --reference refs --reid --review` 仍然有效。

| 選項 | 用途 |
| --- | --- |
| `-i, --input` | 相簿資料夾，亦可直接輸入路徑。 |
| `-r, --reference` | 同一人的一張相片或整個參考資料夾，可重複指定多個檔案。 |
| `-o, --output` | 輸出資料夾。`-i album` 預設為 `album/solocrop-output`，`-d` 預設為 `./solocrop-demo`。 |
| `-b, --reid` | 比對臉孔及全身外觀。 |
| `-g, --group-crop` | 保留場景並遮去旁人。 |
| `-c, --cutout` | 移除背景。 |
| `-s, --recursive` | 掃描相簿的子資料夾並保留目錄結構。 |
| `-R, --review` | 建立 HTML 核對頁。 |
| `-d, --demo` | 使用內附相片和參考照。 |
| `-p, --padding` | 每邊留白比例，範圍為 `0` 至 `1`，預設為 `0.04`。 |
| `-t, --threshold` | 臉孔距離上限，越低越嚴格，預設為 `0.52`。 |
| `-m, --model-dir` | 模型快取目錄，預設為 `~/.solocrop/models`。 |
| `-V, --version` | 顯示已安裝的版本。 |
| `-h, --help` | 顯示選項及範例。 |

## 實測結果

SoloCrop v0.9.0 的 `-b` 模式完成 1614 次測試，通過全部 **35 項檢查**。各項比率須獨立達到 80%，最低一項為 **90.8%**。目標在場但未輸出也算失敗。

<!-- benchmark-table:start -->
| 測試 | 目標在場時成功 | 目標缺席時正確略過 |
| --- | ---: | ---: |
| DeepFace 合照 · 2 張人像照 | **5/5（100.0%）** | 5/5（100.0%） |
| face_recognition 合照 · 2 張人像照 | **4/4（100.0%）** | 4/4（100.0%） |
| DeepFace 合照 · 1 張人像照 | **5/5（100.0%）** | 5/5（100.0%） |
| face_recognition 合照 · 1 張人像照 | **4/4（100.0%）** | 4/4（100.0%） |
| LFW · 人像照 | **98/100（98.0%）** | 100/100（100.0%） |
| LFW · 五人拼圖 | **50/50（100.0%）** | 50/50（100.0%） |
| LFW · 保留組人像照 | **100/100（100.0%）** | 99/100（99.0%） |
| LFW · 保留組五人拼圖 | **48/50（96.0%）** | 49/50（98.0%） |
| Penn-Fudan · 開發組 | **36/36（100.0%）** | — |
| Penn-Fudan · 第二組 | **48/48（100.0%）** | — |
| Penn-Fudan · 追加組 | **45/46（97.8%）** | — |
| DAVIS · 臉部參考照 | **35/37（94.6%）** | 27/27（100.0%） |
| DAVIS · 臉部及全身參考照 | **36/37（97.3%）** | 27/27（100.0%） |
| DAVIS · 另外 4 段影片 | **22/24（91.7%）** | 16/16（100.0%） |
| DAVIS · 17 段動作影片 | **63/68（92.6%）** | 68/68（100.0%） |
| MOT17-02 · 街景 | **36/36（100.0%）** | 32/32（100.0%） |
| MOT17-04 · 街景 | **110/112（98.2%）** | 89/92（96.7%） |
| MOT17-09 · 街景 | **56/56（100.0%）** | 56/56（100.0%） |
| MOT17-11 · 街景 | **83/84（98.8%）** | 69/76（90.8%） |
<!-- benchmark-table:end -->

**如何解讀成績**

- **合照**使用獨立的人像照。須保留目標臉孔、排除已標註的旁人臉孔，並符合取景標準。兩種參考照數量均測試同一批七張相片中的九個案例。
- **LFW** 使用 100 位人物，每人兩張參考照，另用不同照片測試。五人拼圖由獨立人像照並排而成。保留組的 50 人與開發組沒有重疊。
- **Penn-Fudan** 以原圖的局部裁圖作參考。**DAVIS** 使用不同影格。兩者均須保留至少 90% 目標像素，其他已標註前景佔比不超過 10%，邊界框 IoU 至少 0.50。
- **MOT17** 每人使用另外兩個影格作參考，依行人標註框檢查裁切位置，無法量度逐像素的去背品質。

同一影片的影格彼此相關，多數測試集也曾用於開發。換裝、嚴重遮擋或多人外觀相似時，效果可能下降。[評分方式與重現步驟](docs/reid-study.zh-Hant.md) · [逐次測試 CSV](benchmarks/reid/) · [歷史模型比較](docs/model-study.md#繁體中文)

[CI](https://github.com/NathanVong/SoloCrop/actions/workflows/test.yml) 會在 Linux、macOS 和 Windows 上核對已提交的成績、執行內附示範，並測試重複掃描含子資料夾的相簿。每次[發行](https://github.com/NathanVong/SoloCrop/actions/workflows/release.yml)也會在 Linux 上測試 wheel 安裝套件及解壓後的原始碼套件。

---

如果 SoloCrop 幫你節省了整理相片的時間，歡迎在 GitHub 給專案一顆星。
