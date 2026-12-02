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

結果是 `cutouts/group.jpg.png`。初次去背會額外下載約 177 MiB 的 Mask R-CNN 模型，下載後可離線使用。相同的多參考照參數仍可搭配 `--cutout`。

## CLI 選項

| 參數 | 預設 | 用途 |
| --- | --- | --- |
| `folder` | 必填 | 相簿目錄 |
| `-r, --reference` | 必填 | 目標人物的參考照或資料夾，可重複指定 |
| `-o, --output` | `<folder>/solocrop-output` | 輸出目錄 |
| `--padding` | `0.04` | 每邊要求預留的比例 |
| `--threshold` | `0.52` | 臉部距離上限。數值越小越嚴格。 |
| `--cutout` | 關閉 | 輸出透明 PNG |
| `--model-dir` | `~/.solocrop/models` | 模型快取目錄 |

## 實測結果

[模型比較與逐例診斷](docs/model-study.md)

| 測試 | 成功結果 | 前版結果 |
| --- | --- | --- |
| 跨照片裁切，5 位參考人物 × 11 張照片 | 目標在場時 **13/13** 裁切成功，目標缺席時 **42/42** 正確略過 | — |
| 密集合照，7 張各有 3–7 張已標註臉孔的照片 | **27/39** 成功單獨保留目標臉孔，目標缺席時 **7/7** 正確略過 | 22/39 成功分隔 |
| 可見身體保留，17 張開發集照片 | 有可用參考照時 **5/10** 合格，**10/36** 的參考照可用 | 2/10 合格 |
| 可見身體保留，17 張保留集照片 | 有可用參考照時 **3/4** 合格，**4/48** 的參考照可用 | 2/4 合格 |

這些小樣本測試衡量不同結果。保留集的 48 位行人中，有 44 位無法從原圖取得可用的參考臉，因此計入全體行人的合格數為 **3/48**。

### 多張參考照的跨照片測試

測試照片與參考照是不同檔案。合格裁圖須包含目標臉孔中心、排除其他已標註臉孔中心、保留至少 80% 的已標註可見人物框，且人物框 IoU 須達 0.50。這些照片多數是肖像或半身照，裁圖評分使用人物框。上方使用人物像素遮罩的全身測試整體為 3/48。

| 資料集 | 單張參考照 | 兩張參考照 | 兩張參考照時，目標缺席正確略過 |
| --- | --- | --- | --- |
| DeepFace 開發集，34 張、10 人 | 31/34 | 31/34 | 34/34 |
| face_recognition 補充集，7 個案例、5 人 | 6/7 | 6/7 | 7/7 |

[DeepFace 逐例結果](benchmarks/multi-reference.csv) · [補充集逐例結果](benchmarks/multi-reference-secondary.csv)

### 透明去背與矩形裁切比較

| 端到端測試 | 矩形裁切 | 透明去背 |
| --- | ---: | ---: |
| 密集合照，從同一張相片擷取參考照，評估臉孔分隔 | 27/39 | **36/39** |
| 有旁人的跨照片案例，使用兩張獨立參考照 | 6/9 | **7/9** |
| Penn-Fudan 行人，評估可見人物像素 | 3/48 | **4/48** |

Penn-Fudan 有 4 位行人可以取得可用參考臉，透明去背的 4 次都達到像素保留標準。其餘 44 位計入分母。跨照片的 9 個案例使用上方的框評分準則，並只在目標臉孔中心未被去除、旁人臉孔中心均變為透明時合格。修復用於開發的一個遮罩判定案例後，透明去背由 v0.3.0 的 6/9 升到 7/9。9 個目標缺席的案例均被略過。[合照逐例結果](benchmarks/cutout-groups.csv) · [跨照片結果](benchmarks/cutout-cross-crowds.csv) · [補充結果](benchmarks/cutout-secondary.csv) · [行人結果](benchmarks/cutout-pedestrians.csv)

<details>
<summary>評分準則與逐例結果</summary>

- **跨照片裁切。** 裁圖須包含目標臉孔中心、排除其他已標註人物的臉孔中心，且人物框交並比 IoU ≥ 0.50。測試使用不同照片作參考，這些照片曾用於開發。[標註](benchmarks/cases.json) · [結果](benchmarks/results.csv)
- **密集合照。** 裁圖只可包含所選的已標註臉孔中心。參考照取自原圖，39 次目標在場測試也計入參考照無法使用的案例。每張照片另測一次目標缺席。此指標衡量臉孔分隔。[結果](benchmarks/groups.csv)
- **可見身體保留。** Penn-Fudan 的人物遮罩用於評分。合格裁圖須保留 ≥ 90% 的目標標註像素、裁圖內旁人像素佔已標註人物像素 ≤ 10%，且人物框 IoU ≥ 0.50。參考照取自原圖中標註人物框的上方三分之一。兩組樣本從依檔名排序的 170 張照片中每十張取一張，起點各異。這組照片原作保留評估，後來再次用於改良裁切規則。[開發集結果](benchmarks/pedestrians-dev.csv) · [保留集結果](benchmarks/pedestrians-holdout.csv)

</details>

<details>
<summary>模型與裁切流程</summary>

1. **比對臉孔。** dlib HOG 偵測臉孔，以五點地標對齊，再由 dlib ResNet v1 產生 128 維特徵。若多張臉符合門檻，最佳匹配必須夠接近參考照，且與次佳匹配的特徵距離至少相差 0.10。若整張照片找不到匹配，SoloCrop 會放大人物框上半部再找一次。有多張參考照時，會取最接近的兩張參考照的平均距離。
2. **定位身體。** MobileNet-SSD 以 300 × 300 解析度偵測人物，信心門檻為 0.45。人物框重疊時，SoloCrop 依臉孔在人物框中的位置配對，兩者須有明確的相互對應才會採用。
3. **裁切原圖。** 前後排人物可用垂直裁切分隔臉孔，前提是能保留至少 80% 的偵測人物框高度。原裁切方法失敗時，會比較不同裁切邊界。備用裁切保留目標臉孔以及至少 80% 的人物框高度和 60% 的寬度，必要時避開旁人偵測臉框的中央區域。若重疊的旁人框沒有可用的臉孔定位，則必須排除整個旁人框，並保留至少 90% 的估算目標人物框面積。
4. **輸出透明去背圖。** 使用 `--cutout` 時，Mask R-CNN 會估算人物遮罩。若多個相似遮罩都包含目標臉孔，SoloCrop 可以選擇與已獨立定位的旁人遮罩重疊明顯較少的候選。若仍無法判定，則略過該張相片。

</details>

<details>
<summary>重現基準測試與功能測試</summary>

在目前啟用的 Python 環境安裝 SoloCrop，然後從專案根目錄執行以下指令。

```sh
git clone https://github.com/ageitgey/face_recognition.git face-fixtures
git -C face-fixtures checkout 9f3061aaeed9a8756d2c970f5dfe066617a8281d
python benchmarks/evaluate.py face-fixtures
python benchmarks/multi_reference.py face-fixtures --cases benchmarks/multi-reference-secondary.json
```

```sh
git clone https://github.com/davisking/dlib.git dlib-fixtures
git -C dlib-fixtures checkout a7b38a1f12fda2e99f207d501ff9c8a5d040b90f
python benchmarks/groups.py dlib-fixtures/examples/faces
```

```sh
git clone https://github.com/swallan/PennFudanPed.git pedestrian-fixtures
git -C pedestrian-fixtures checkout ec1d4583fb436b14e2062587c8b28a5018668a5e
python benchmarks/pedestrians.py pedestrian-fixtures
python benchmarks/pedestrians.py pedestrian-fixtures --offset 5
```

```sh
git clone https://github.com/serengil/deepface.git deepface-fixtures
git -C deepface-fixtures checkout 632617bfae55a9cc4d100bfbb9535249954d57a8
python benchmarks/multi_reference.py deepface-fixtures
```

安裝透明去背的選用套件後，可重跑兩種輸出比較。

```sh
python benchmarks/groups.py dlib-fixtures/examples/faces --cutout
python benchmarks/multi_reference.py deepface-fixtures --cutout --with-bystanders
python benchmarks/multi_reference.py face-fixtures --cutout --cases benchmarks/multi-reference-secondary.json
python benchmarks/pedestrians.py pedestrian-fixtures --offset 5 --cutout
```

```sh
python -m unittest discover -s tests -v
python tests/gallery_smoke.py
```

</details>

---

如果 SoloCrop 幫你省下整理照片的時間，可以在 GitHub 收藏這個專案。[前往 SoloCrop](https://github.com/NathanVong/SoloCrop)
