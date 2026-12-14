# SoloCrop 評測方法

[English](reid-study.md) · [繁體中文](reid-study.zh-Hant.md) · [專案首頁](../README.zh-Hant.md)

## 最新成績

[逐次測試結果](../benchmarks/reid/)使用 SoloCrop v0.8.0 的 `-b` 模式，臉孔距離上限為預設的 `0.52`，留白比例為 `0.04`。650 次測試分為 **23 項檢查**，每項均須獨立達到 80%。所有案例都計入分母。略過在場目標、目標缺席時仍有輸出，或沒有可用參考照，均算失敗。

<!-- benchmark-table:start -->
| 測試 | 目標在場時成功 | 目標缺席時正確略過 |
| --- | ---: | ---: |
| DeepFace 合照 · 2 張人像照 | **5/5（100.0%）** | 5/5（100.0%） |
| face_recognition 合照 · 2 張人像照 | **4/4（100.0%）** | 4/4（100.0%） |
| DeepFace 合照 · 1 張人像照 | **5/5（100.0%）** | 5/5（100.0%） |
| face_recognition 合照 · 1 張人像照 | **4/4（100.0%）** | 4/4（100.0%） |
| Penn-Fudan · 開發組 | **35/36（97.2%）** | — |
| Penn-Fudan · 第二組 | **47/48（97.9%）** | — |
| Penn-Fudan · 追加組 | **42/46（91.3%）** | — |
| DAVIS · 臉部參考照 | **34/37（91.9%）** | 27/27（100.0%） |
| DAVIS · 臉部及全身參考照 | **35/37（94.6%）** | 27/27（100.0%） |
| DAVIS · 另外 4 段影片 | **22/24（91.7%）** | 16/16（100.0%） |
| DAVIS · 17 段動作影片 | **62/68（91.2%）** | 68/68（100.0%） |
| MOT17-02 · 街景 | **36/36（100.0%）** | 32/32（100.0%） |
| MOT17-09 · 第二個街景 | **56/56（100.0%）** | 53/56（94.6%） |
<!-- benchmark-table:end -->

## 各組測試量度甚麼

### 合照

[DeepFace](../benchmarks/multi-reference.json) 和 [face_recognition](../benchmarks/multi-reference-secondary.json) 清單記錄參考照、目標臉孔中心、其他可見臉孔的中心與預期裁切範圍。同一批九個合照案例分別使用一張和兩張人像照測試，每次也會用一名缺席人物做對照。合格裁圖須保留目標臉孔中心、排除所有已標註的旁人臉孔中心、涵蓋至少 80% 目標框面積，並與目標框有至少 0.50 的交並比（IoU）。

### 可見身體保留率

Penn-Fudan 和 DAVIS 使用像素標註。合格裁圖須保留**至少 90% 的目標可見像素**。在留下且已標註為前景的像素中，屬於其他物件的比例**不得超過 10%**。物件標註可包括背包。輸出框與目標可見範圍的 **IoU 也須至少 0.50**。Penn-Fudan 採用含留白的裁切框，DAVIS 採用裁切範圍內不透明像素的邊界框。未標註的背景不計入其他前景的比例。

- **Penn-Fudan** 從按檔名排序的清單，以 0、5、2 為起始偏移量，每十張取一張。每人的參考照取自本人標註框的上三分之一，放大兩倍。此測試量度同一張相片內的配對與取景，無法證明跨相片辨認能力。這組沒有缺席測試。\n- **DAVIS 人像照**使用來自其他影格的兩張臉部裁圖。下一列在相同案例加上兩張全身裁圖。兩組均使用 `dance-twirl`、`india` 和 `lab-coat`。\n- **另外四段 DAVIS 影片**使用兩張全身參考照，影片為 `breakdance`、`judo`、`loading` 和 `parkour`。參考及評分影格編號均固定於 [full_body.py](../benchmarks/full_body.py)。\n- **DAVIS 動作照**使用訓練集中的 17 段影片，每段取一名已標註人物。首尾兩個影格提供參考裁圖，將其間隔五等分，取四個分界影格評分。每次缺席測試採用下一段影片的參考照，最後一段則使用第一段的參考照。

### 街景

[mot.py](../benchmarks/mot.py) 在推論前，從 1080p 的 MOT17-02 和 MOT17-09 訓練影片按標註選取行人軌跡。每人至少須有 60 個合資格影格。行人框須完全位於畫面內，寬度至少 48 像素、高度至少 180 像素、標註可見度至少 80%。首尾兩個合資格行人框作為參考，從中間等距抽取四個樣本評分。若有足夠影格，則在完整有效軌跡開始前或結束後超過 15 個影格的位置抽取缺席樣本。

MOT17-02 有九條合資格軌跡，MOT17-09 有十四條。裁圖的不透明部分邊界框與目標框的 **IoU 須至少 0.50**，並高於與同一影格中每個其他有效行人框的 IoU。這些標註量度位置，因此無法判斷去除了多少旁人的像素。

## 配對流程

1. SoloCrop 先檢查參考照是否為原圖中能唯一定位的裁圖。細小裁圖須能逐像素精確重建。此步驟有助 Penn-Fudan 的成績。\n2. dlib 和 YuNet 偵測臉孔，再以 dlib 特徵與參考照比對。若有兩張近距離人像照，首次配對失敗後可用 SFace 從不同旋轉角度再檢查臉孔。\n3. Mask R-CNN ResNet-50 FPN v2 提供人物遮罩。OSNet x1.0 比較原始全身裁圖、去背裁圖及旋轉後的影像。三個水平區域的前景顏色分佈可區分相似衣著。證據較弱時，還可透過幾何位置一致的 SIFT 特徵確認配對。\n4. 人物遮罩明顯重疊時，程式會用左右翻轉的影像再試。新結果須保留整體前景，並大幅減少重疊。遇到橫向姿勢或遮罩碎片，若旋轉後只有一個遮罩與原結果吻合，便可用來補回漏掉的四肢。

此版本沿用原有模型權重。[OSNet x1.0](https://github.com/KaiyangZhou/deep-person-reid) 使用 MSMT17 訓練，透過 ONNX Runtime 在 CPU 上運行。可查閱固定版本的[模型下載清單](../src/solocrop/models.py)、[分割模型](../src/solocrop/segmentation.py)、[OSNet 模型](../src/solocrop/reid.py)及 [SFace 模型](../src/solocrop/sface.py)。

## 限制

這些是回歸測試。部分測試重用了相同人物和影格，合併成單一百分比容易高估樣本的多樣性。合照樣本較少，影片的光線、背景和衣著也往往相近。部分資料集曾用於調整配對規則。換裝、前景擁擠或臉孔被遮擋，都可能令程式漏認或認錯人。建議加上 `-R` 核對結果。

在 68 次目標在場的動作照測試中，程式略過了兩次，另有四張裁圖未達保留率、其他前景佔比或重疊度門檻。MOT17-09 的 56 次目標缺席測試中有三次誤輸出。詳見[動作照測試紀錄](../benchmarks/reid/davis-motion.csv)和[街景測試紀錄](../benchmarks/reid/mot17-09.csv)。

## 重現測試

### 1. 核對已發表成績

在專案根目錄使用 Python 3.12 核對已提交的 CSV。此步驟無須下載模型，會檢查測試次數、重複案例及每項比率的門檻。文件檢查會比對兩種語言的內容與測試結果。

```sh
python benchmarks/check_reid.py benchmarks/reid
python benchmarks/check_readme.py
```

### 2. 準備 CPU 環境

如要重新推論，請安裝 [uv](https://docs.astral.sh/uv/getting-started/installation/)，再於專案根目錄執行以下指令。評測程式會按需下載預訓練權重。比對特定版本時，請使用該版本的發行標籤。

```sh
uv venv --python 3.12
uv pip install --torch-backend cpu ".[cutout]"
```

已發表的 CPU 測試使用 Linux x86-64、Python 3.12.14、dlib-bin 20.0.1.post1、OpenCV 4.14.0.94、Pillow 12.3.0、NumPy 2.5.4、PyTorch 2.15.0+cpu、TorchVision 0.29.2+cpu 和 ONNX Runtime 1.32.0。執行環境差異可能影響接近門檻的偵測結果。評測程式將各程式庫的 CPU 執行緒數設為一，以便重現測試。

### 3. 準備測試資料

請使用新的 `fixtures/` 目錄。合照評測程式會在評分前檢查 Git 版本，請保留各專案內的 `.git` 目錄。

```sh
git clone https://github.com/serengil/deepface.git fixtures/deepface
git -C fixtures/deepface checkout 632617bfae55a9cc4d100bfbb9535249954d57a8
git clone https://github.com/ageitgey/face_recognition.git fixtures/face_recognition
git -C fixtures/face_recognition checkout 9f3061aaeed9a8756d2c970f5dfe066617a8281d
git clone https://github.com/swallan/PennFudanPed.git fixtures/PennFudanPed
git -C fixtures/PennFudanPed checkout ec1d4583fb436b14e2062587c8b28a5018668a5e
```

下載 [DAVIS 2017 的 480p 訓練及驗證集](https://davischallenge.org/davis2017/code.html)和 [MOT17 訓練集](https://motchallenge.net/data/MOT17/)。請使用原始標註並遵守各資料集的條款。`benchmarks/reid/` 僅提供測試紀錄。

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

已發表的前三列 DAVIS 測試採用這份[驗證集](https://github.com/sangwon0202/DAVIS2017_validation/tree/21a916ffe2400e5b38574fcf308e69ba9a367bca/DAVIS_VAL)。動作照評測採用這份[固定版本的訓練集](https://github.com/bhavyaajani/DAVIS2017/tree/6f1fa551ae141a9b9cef9e8beb4feef3a6a61d17)內的 `DAVIS/Train` 及 `DAVIS/Train_Annotated`。街景測試使用 [MOT17-02](https://github.com/bhoomi273/MOT17-Tracking-Project/tree/5f2d8e76c24b389c0883929052c15d55c76469eb/data/MOT17/train/MOT17-02-FRCNN)、[MOT17-09 影像](https://github.com/SlimaneBouss/MOT17/tree/61307be92423e6c1b69152adae1c2eeb5ae16f9e/MOT17/train/MOT17-09-FRCNN/img1)和 [MOT17-09 標註](https://github.com/mive93/tkMetrics/blob/2668d45d1b0a49bf3d9091bb776aada63de46ba0/data/gt/MOT17-09-FRCNN/gt/gt.txt)。

### 4. 執行推論並評分

使用上述 CPU 環境執行全套測試。每組評測完整執行後，會替換指定輸出目錄中的相應 CSV。如要保留多次結果，請使用不同的輸出目錄。

```sh
uv run --no-sync python benchmarks/run_reid.py fixtures -o results
```

如想先試跑較小的測試，可只指定兩組合照。部分測試只檢查指定項目。持續整合會檢查已提交的成績並測試內附相片，外部資料集的完整推論則需另外執行。

```sh
uv run --no-sync python benchmarks/run_reid.py fixtures -o groups --only deepface face-recognition
```

### 5. 檢查完整相簿

如要檢查完整相簿，可移除旁人臉孔篩選條件。兩份清單涵蓋 **39 張相片中的 41 組人物與相片配對**，包括上文的九個合照案例。分別用一張及兩張參考照測試，[DeepFace 結果](../benchmarks/reid/diagnostics/deepface-all.csv)在兩種設定下均為 34/34 張裁圖達標、34/34 次正確略過。[face_recognition 結果](../benchmarks/reid/diagnostics/face-recognition-all.csv)在兩種設定下均為 7/7 張裁圖達標、7/7 次正確略過。參考照與評分相片來自不同檔案。額外的 32 個案例沒有已標註的旁人臉孔。由於樣本有重疊，這些結果與 23 項檢查分開列出。

```sh
uv run --no-sync python benchmarks/multi_reference.py fixtures/deepface --reid > results/deepface-all.csv
uv run --no-sync python benchmarks/multi_reference.py fixtures/face_recognition --reid --cases benchmarks/multi-reference-secondary.json > results/face-recognition-all.csv
```
