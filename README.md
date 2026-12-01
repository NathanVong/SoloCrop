# SoloCrop

給 SoloCrop 一個相簿和一張單人參考照，它會在每張相片中尋找同一個人，以偵測到的人物範圍裁成獨立相片。站姿照會盡量保留頭到腳；半身照則保留畫面內可見的部分。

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

SoloCrop 用 dlib 找出臉孔並比對參考照，再用 MobileNet-SSD 找出對應的人物框，從原始解析度裁切。若找不到唯一相符的臉、臉孔無法對應到唯一人物框，或裁切會與其他已偵測的人物重疊，工具會列出原因並略過該張。這是矩形裁切，會保留框內背景。側臉、遮擋、遠距離小臉或漏偵測可能影響結果。

每次執行會列出輸出、略過與錯誤張數。正常完成（含略過）回傳 0，讀寫或模型錯誤回傳 1，參數格式錯誤回傳 2。

## 開發

```sh
python -m pip install -e .
python -m unittest discover -s tests -v
```

GitHub Actions 設有 Linux、macOS 與 Windows 三個測試工作。模型來源與授權請參閱上游專案。[dlib-models](https://github.com/davisking/dlib-models) · [MobileNet-SSD](https://github.com/chuanqi305/MobileNet-SSD)
