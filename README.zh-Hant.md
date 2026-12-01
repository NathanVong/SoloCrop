# SoloCrop

[English](README.md) · 繁體中文

用一張參考照，從整個相簿裁出同一個人。SoloCrop 在本機比對臉孔，再按畫面中可見的人物範圍裁切。適合從活動相片整理個人精選，也會保留原始相片供覆核。

## 多人合照實例

![同一張真實合照](docs/gallery/group/input.jpg)

| 以左方人物為目標 | 以右方人物為目標 |
| --- | --- |
| ![左方人物輸出](docs/gallery/group-obama/input.jpg) | ![右方人物輸出](docs/gallery/group-biden/input.jpg) |

兩張裁圖使用不同參考照與相同預設設定。當人物框重疊，工具會盡量保留目標人物的高度，並收窄左右邊界以排除旁人的臉。矩形仍可能留下旁人的衣袖，或裁掉目標張開的手臂。[照片來源](https://github.com/ageitgey/face_recognition/tree/9f3061aaeed9a8756d2c970f5dfe066617a8281d/examples)

## 看看實際輸出

![由 Eileen Collins 與 Grace Hopper 兩張肖像並排組成的示範輸入](docs/gallery/album/pair.jpg)

| 選擇的參考照 | SoloCrop 實際輸出 |
| --- | --- |
| <img src="docs/gallery/collins-ref.jpg" alt="Collins 參考照" width="90"> | <img src="docs/gallery/collins/pair.jpg" alt="裁出的 Collins 太空衣肖像" width="225"> |
| <img src="docs/gallery/hopper-ref.jpg" alt="Hopper 參考照" width="90"> | <img src="docs/gallery/hopper/pair.jpg" alt="裁出的 Hopper 海軍制服肖像" width="225"> |

同一張輸入，只更換參考照。為方便重現，示例將兩張公開肖像並排，參考照取自各自原圖。下方準確率測試另外使用不同照片。攝影來源為 NASA 與美國海軍。[Collins 原圖說明](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.astronaut) · [Hopper 原圖與授權](https://commons.wikimedia.org/wiki/File:Grace_Hopper.jpg)

安裝後可在專案根目錄重現第一張輸出：

```sh
solocrop docs/gallery/album -r docs/gallery/collins-ref.jpg -o demo-output
```

## 模型與實測

dlib 的 HOG 正面臉孔偵測器先定位臉孔，五點地標模型校正角度，再由 dlib ResNet v1 產生 128 維臉部特徵。預設接受歐氏距離 ≤ 0.52 的唯一匹配。OpenCV 執行 MobileNet-SSD（300 × 300），保留信心分數 ≥ 0.45 的人物框，再把裁切座標映回原始解析度。

在 Linux 使用預設設定，將 5 位人物的參考照分別與 11 張測試照片配對，共 55 次。每張測試照片預先手標目標臉部中心與可見人物框。

| 測量項目 | 結果 |
| --- | --- |
| 目標在場，成功比對到正確臉孔 | 11 / 13（85%） |
| 目標在場，成功輸出合格裁圖 | 11 / 13（84.6%） |
| 目標缺席，正確略過 | 42 / 42 |
| 已輸出裁圖中符合評分條件 | 11 / 11 |

合格裁圖須包含目標臉部中心、排除其他已標註人物的臉部中心，且與手標人物框的交並比（IoU）至少為 0.5。13 次目標在場的配對中，有 2 次未認出目標，其餘 11 次成功輸出。三張有多位人物的照片各指定兩位目標，6 次均合格。此組照片曾用於開發裁切規則。樣本小，多次配對共用同一張照片；結果不足以推算一般相簿的命中率，亦未單獨驗證全身完整度。[逐例結果](benchmarks/results.csv) · [人工標註](benchmarks/cases.json)

重跑測試需先安裝本專案，再取得固定版本的測試圖片：

```sh
git clone https://github.com/ageitgey/face_recognition.git face-fixtures
git -C face-fixtures checkout 9f3061aaeed9a8756d2c970f5dfe066617a8281d
python benchmarks/evaluate.py face-fixtures
```

## 安裝

建議使用 64 位元 Python 3.12。在專案目錄執行以下指令。

**macOS 或 Linux**

```sh
python3 -m venv .venv
.venv/bin/python -m pip install .
.venv/bin/solocrop "./旅行相簿" --reference "./參考照.jpg"
```

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install .
.\.venv\Scripts\solocrop.exe ".\旅行相簿" --reference ".\參考照.jpg"
```

上述指令直接使用虛擬環境中的執行檔。以下簡寫適用於已啟用虛擬環境的終端機。安裝依賴需要適用於該作業系統、CPU 架構和 Python 版本的 dlib-bin 與 OpenCV 套件。

## 使用方式

```sh
solocrop "./旅行相簿" -r "./參考照.jpg" -o "./人物精選"
```

選一張只有目標人物、五官清晰的正面照。工具會處理資料夾第一層的 JPEG、PNG 和靜態 WebP，自動校正 EXIF 方向。預設輸出到相簿內的 `solocrop-output`，保留原檔名。參考照若在輸入目錄內會被略過。工具保留原圖與既有輸出；要比較設定，請指定新的輸出資料夾。

| 選項 | 用途 |
| --- | --- |
| `--padding 0.04` | 每邊預留人物寬或高的 4%。若留白會帶入其他已偵測人物，會縮回人物框。 |
| `--threshold 0.52` | 容許的臉部特徵距離上限。調低可減少誤認，也可能略過更多相片。 |
| `--model-dir PATH` | 指定模型快取目錄，預設在使用者目錄下的 `.solocrop/models`。 |

第一次使用會從上游下載約 49 MiB 模型檔，核對 SHA-256 後快取。之後可離線處理，照片與臉部比對均留在本機。

## 裁切與略過條件

SoloCrop 用 dlib 找出臉孔並比對參考照，再用 MobileNet-SSD 找出對應的人物框，從原始解析度裁切。若找不到唯一相符的臉、臉孔無法對應到唯一人物框，或無法在保留目標臉孔時分隔旁人臉孔，工具會列出原因並略過該張。這是矩形裁切，會保留框內背景。側臉、遮擋、遠距離小臉或漏偵測可能影響結果。

每次執行會列出輸出、略過與錯誤張數。正常完成（含略過）回傳 0，讀寫或模型錯誤回傳 1，參數格式錯誤回傳 2。

## 開發

```sh
python -m pip install -e .
python -m unittest discover -s tests -v
```

GitHub Actions 設有 Linux、macOS 與 Windows 三個測試工作。模型來源與授權請參閱上游專案。[dlib-models](https://github.com/davisking/dlib-models) · [MobileNet-SSD](https://github.com/chuanqi305/MobileNet-SSD)
