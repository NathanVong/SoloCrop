# SoloCrop 指令教學

[English](usage.md) · [繁體中文](usage.zh-Hant.md) · [專案 README](../README.zh-Hant.md)

先用內附的六人合照試跑，再把相同指令套用到自己的相簿。

## 準備終端機

1. 在 macOS 或 Linux 開啟終端機，在 Windows 開啟 PowerShell。用 Git 下載專案並進入專案目錄。

   ```sh
   git clone https://github.com/NathanVong/SoloCrop.git
   cd SoloCrop
   ```

   如果已下載專案，直接從該資料夾開啟終端機即可。下方指令的路徑都以這個資料夾為起點。

2. 安裝 64 位元 Python 3.12 後，建立虛擬環境並安裝 SoloCrop。

   **macOS / Linux**

   ```sh
   python3.12 -m venv .venv
   . .venv/bin/activate
   python -m pip install .
   ```

   **Windows PowerShell**

   ```powershell
   py -3.12 -m venv .venv
   .\.venv\Scripts\python.exe -m pip install .
   .\.venv\Scripts\Activate.ps1
   ```

   若 PowerShell 阻擋啟用指令碼，把以下每個指令開頭的 `solocrop` 換成 `.\.venv\Scripts\solocrop.exe`。

3. 確認已安裝的指令能顯示說明。若之後開了新的終端機，請回到專案目錄並重新啟用虛擬環境。

   ```sh
   solocrop --help
   ```

## 例子一 · 裁切內附相片

1. 第一個參數是內附的相簿資料夾，裡面只有 `group.jpg`。用 `-r` 指定坐著的人作為參考，用 `-o` 指定輸出資料夾。

   ```sh
   solocrop docs/gallery/six/album -r docs/gallery/six/left.png -o picks-seated
   ```

   第一次裁切會下載約 49 MiB 的模型並核對檔案校驗碼。之後可用已快取的模型離線執行。

2. 確認終端機顯示以下摘要。

   ```text
   Saved 1, skipped 0, errors 0 / 已輸出 1 張，略過 0 張，錯誤 0 張
   ```

3. 從專案目錄開啟 `picks-seated/group.jpg`，跟原圖比較。SoloCrop 會保留原圖，並以相同檔名將裁圖寫入輸出資料夾。[原圖](gallery/six/album/group.jpg) · [預期裁圖](gallery/six/left/group.jpg)

## 例子二 · 改選另一位人物

1. 沿用同一個相簿，將參考照換成 `standing.png`。指定新的輸出資料夾，就能同時保留兩張裁圖。

   ```sh
   solocrop docs/gallery/six/album -r docs/gallery/six/standing.png -o picks-standing
   ```

2. 開啟 `picks-standing/group.jpg`，並與 `picks-seated/group.jpg` 比較。SoloCrop 每次執行使用一張參考照，所以每位人物各跑一次，即可分別輸出。[站著的人物預期裁圖](gallery/six/standing/group.jpg)

## 例子三 · 處理自己的相簿

1. 在專案目錄建立名為 `My Photos` 的相簿資料夾，放入幾張 JPEG、PNG 或靜態 WebP 照片。另將一張名為 `reference.jpg` 的參考照放在專案目錄，選一張只有一個清楚臉孔的照片。

   ```text
   SoloCrop/
   ├── My Photos/
   │   ├── trip-01.jpg
   │   └── trip-02.png
   └── reference.jpg
   ```

2. 執行下方指令。如果用了不同路徑，就替換引號內的名稱。引號會讓 `My Photos` 這類含空格的路徑成為一個參數。SoloCrop 掃描直接放在該資料夾內的檔案。

   ```sh
   solocrop "My Photos" -r "reference.jpg" -o "My Picks"
   ```

3. 到 `My Picks/` 找裁圖。例如 `trip-01.jpg` 成功比對並裁切時，結果會儲存在 `My Picks/trip-01.jpg`。每行 `Skipped` 或 `Error` 都會列出檔名與原因。

4. 若想用預設輸出位置，省略 `-o`。下方指令會將裁圖寫入 `My Photos/solocrop-output/`。

   ```sh
   solocrop "My Photos" -r "reference.jpg"
   ```

## 例子四 · 試試更緊的裁切與更嚴格的比對

1. 再跑一次內附的站姿示例，去掉額外留白並降低臉孔距離門檻。

   ```sh
   solocrop docs/gallery/six/album -r docs/gallery/six/standing.png --padding 0 --threshold 0.45 -o picks-strict
   ```

2. 比較 `picks-strict/group.jpg` 和 `picks-standing/group.jpg`。留白預設為 `0.04`，在空間允許時每邊預留 4%。設成 `0` 會去掉這部分額外留白。臉孔距離門檻預設為 `0.52`，降至 `0.45` 會要求更接近參考照的匹配，可能略過更多照片。
3. 測試其他設定時，請用 `-o` 指定新的資料夾。如果相同檔名的裁圖已存在，SoloCrop 會略過該檔案。

## 例子五 · 一次比對同一人的多張參考照

1. 準備同一人的幾張相片，例如一張正面和一張略側面的照片。每張只留一個清楚可辨識的臉孔。
2. 每張參考照各加一個 `-r`。這次輸出到新的資料夾，可以和例子三的結果比較。

   ```sh
   solocrop "My Photos" -r "front.jpg" -r "angle.jpg" -o "My Picks Multi"
   ```

3. 若已把參考照集中在 `My References`，可用資料夾路徑代替逐張指定。程式只讀取該資料夾第一層支援的相片。

   ```sh
   solocrop "My Photos" -r "My References" -o "My Picks Folder"
   ```

4. 到所選的輸出資料夾檢查裁圖。SoloCrop 會用整組參考照搜尋同一人。若其中一張無法辨識唯一臉孔，終端機會指出該檔案，方便更換後重跑。

## 例子六 · 把指定人物輸出成透明 PNG

1. 先安裝透明去背的選用套件。[透明去背安裝方式](../README.zh-Hant.md#透明去背)
2. 把 `--cutout` 加到例子五的資料夾用法，另外指定輸出資料夾。

   ```sh
   solocrop "My Photos" -r "My References" --cutout -o "My Cutouts"
   ```

3. 在 `My Cutouts` 內查看結果。如果 `trip-01.jpg` 找到匹配人物，輸出為 `trip-01.jpg.png`。這樣相同主檔名的 JPEG 和 PNG 也能分別輸出。

## 查看執行結果

| 訊息 | 如何檢查 |
| --- | --- |
| `No matching face` | 換一張同一人物、臉孔更清楚的參考照。相簿裡的相片也需要能偵測到目標臉孔。 |
| `Expected one reference face` | 使用只有一個臉孔的肖像，或先手動裁切參考照，只留下指定人物的臉。 |
| `No supported photos found` | 檢查相簿資料夾第一層的檔案。若相片放在子資料夾，先移幾張支援格式的相片到第一層。 |
| `Output already exists` | 查看既有裁圖，或改用新的 `-o` 資料夾重跑以比較結果。 |

執行 `solocrop --help` 可查看所有參數。[CLI 選項](../README.zh-Hant.md#cli-選項)

## 保留合照中的場景

1. 將同一人的兩張或以上單人照放入 `reference-photos/`，把合照放入 `album/`。
2. 在已啟用的虛擬環境、專案根目錄中執行以下指令。
3. 打開 `picks/` 裡的 PNG。透明區域是被移除的旁人，背景仍然可見。若一組參考照中有相片偵測到零張或多張臉孔，CLI 會列出檔名並繼續使用其餘可用人像；所有參考照都無法使用時會停止。

```sh
python -m pip install ".[cutout]"
solocrop "./album" -r "./reference-photos" --group-crop -o "./picks"
```

## 用全身參考照補足臉孔比對

`--reid` 會用臉孔辨認目標，並在臉孔證據不足時，用 OSNet 比較人物外觀。準備一張清楚的臉部近照，再加一至兩張同一人的可見全身照。全身外觀比對會比較原圖與去背景後的 OSNet 特徵，也會檢查上下倒轉的外觀和人物遮罩內的顏色。此方法最適合同一場活動中衣著相近的照片。靠全身外觀選出的裁切圖會使用透明背景。

在已啟用的 Python 環境、專案根目錄中執行以下指令。輸出的 PNG 會用人物遮罩移除偵測到的旁人。有兩張臉部近照且第一個模型未能配對時，第二個臉孔模型會檢查旋轉後的影像。SoloCrop 會下載並校驗 OSNet 權重（約 8 MiB），並在用到 SFace 時下載其權重（約 37 MiB）。

```sh
python -m pip install ".[cutout]"
solocrop "./album" -r "./reference-photos" --reid -o "./picks"
```
