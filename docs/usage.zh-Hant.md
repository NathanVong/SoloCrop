# SoloCrop 指令教學

[English](usage.md) · [繁體中文](usage.zh-Hant.md) · [專案說明](../README.zh-Hant.md)

先試用內附的六人合照，再換成自己的相簿和幾張目標人物的參考照。

## 設定終端機

1. [安裝 uv](https://docs.astral.sh/uv/getting-started/installation/)。在 macOS 或 Linux 開啟終端機，Windows 則開啟 PowerShell。切換到你想使用的工作資料夾。
2. 選擇下方其中一種安裝方式。完整版支援在 Linux x64/ARM64、Windows x64 和 Apple 晶片 Mac 上執行所有範例。Intel Mac 可安裝基本版。
3. 輸入 `solocrop -V` 確認版本，輸入 `solocrop -h` 查看選項。如果找不到指令，請執行 `uv tool update-shell`，然後重新開啟終端機。

### 完整版安裝

```sh
uv tool install --python 3.12 --torch-backend cpu "https://github.com/NathanVong/SoloCrop/releases/download/v0.9.0/solocrop_cli-0.9.0-py3-none-any.whl[cutout]"
```

### 基本版安裝

如只需矩形人臉裁切和本機核對頁，可選擇較小的基本版。用到 `-b`、`-g` 或 `-c` 的範例需要完整版。

```sh
uv tool install --python 3.12 "https://github.com/NathanVong/SoloCrop/releases/download/v0.9.0/solocrop_cli-0.9.0-py3-none-any.whl"
```

已安裝舊版時，可在所選指令的 `uv tool install` 後加入 `--force`，然後用 `solocrop -V` 確認看到 `SoloCrop 0.9.0`。

## 1. 無須準備檔案，直接試用

用 `-d` 執行示範，並用 `-R` 產生本機核對頁。兩個開關可合併輸入。

```sh
solocrop -dR
```

首次執行會下載約 49 MiB 的模型並驗證檔案雜湊值。如果輸出資料夾原本是空的，你會看到以下最後一行。

```text
Saved 1, skipped 0, errors 0 / 已輸出 1 張，略過 0 張，錯誤 0 張
```

開啟 `solocrop-demo/review.html`，即可比較[原圖](gallery/six/album/group.jpg)和儲存為 `solocrop-demo/group.jpg` 的[坐著的人物裁圖](gallery/six/left/group.jpg)。想在另一個資料夾再試一次，可執行 `solocrop -dR -o second-demo`。

## 2. 在同一張合照選另一個人

建立 `gallery-album/`，將 [group.jpg](https://raw.githubusercontent.com/NathanVong/SoloCrop/v0.9.0/docs/gallery/six/album/group.jpg) 存入其中。把 [standing.png](https://raw.githubusercontent.com/NathanVong/SoloCrop/v0.9.0/docs/gallery/six/standing.png) 存在資料夾旁邊。用 `-i` 指定相簿、`-r` 指定新參考照、`-o` 指定輸出資料夾。

```sh
solocrop -i gallery-album -r standing.png -o picks-standing
```

將 `picks-standing/group.jpg` 與[預期結果](gallery/six/standing/group.jpg)比較。要分別裁出多個人，請每人各執行一次，每次選用不同的輸出資料夾。

## 3. 從整個相簿裁出同一人

1. 把 JPEG、PNG 或靜態 WebP 相片複製到 `album/`。SoloCrop 預設只讀取該資料夾第一層的檔案。
2. 另建 `refs/`，只放**同一人**的參考照。先選正面和稍微側面的臉部近照。使用 `-b` 時，可再加入一至兩張穿著當天服裝的全身照。
3. 在終端機進入 `album/` 和 `refs/` 的上層資料夾。檔案結構可參考下方範例。

```text
.
├── album/
│   ├── trip-01.jpg
│   └── trip-02.jpg
└── refs/
    ├── front.jpg
    ├── side.jpg
    └── outfit.jpg
```

執行臉孔和全身比對，並產生核對頁。

```sh
solocrop -i album -r refs -bR -o picks
```

開啟 `picks/review.html`。若第一張相片成功配對，裁圖會儲存為 `picks/trip-01.jpg.png`。保留原副檔名可避免 `trip-01.jpg` 和 `trip-01.png` 輸出時撞名。取消勾選「**已輸出**」和「**現有輸出**」即可查看略過和出錯的檔案。核對頁使用本機絕對路徑，建議在移動相簿之前查看。

換了衣服後仍可透過臉孔配對。全身比對最適合同一場活動。若只提供臉部近照，`-b` 就沒有服裝樣本可供比較。如果目標被遮擋或幾位人物外觀相似，工具可能略過相片或選錯人。分享前請核對結果。

終端機會顯示進度，例如 `[3/48]`。多張參考照中，像素完全相同的副本只計一次。損壞或無法使用的參考照會被列出及略過。若沒有可用參考照，程式會停止。

### 用同一條指令試跑三張相片

請使用新的資料夾。這次的參考照和相簿相片來自不同照片。下載下列五個檔案，按表格命名及存放。

| 資料夾 | 儲存以下檔案 |
| --- | --- |
| `refs/` | [front.jpg](https://raw.githubusercontent.com/ageitgey/face_recognition/9f3061aaeed9a8756d2c970f5dfe066617a8281d/examples/obama.jpg) · [side.jpg](https://raw.githubusercontent.com/ageitgey/face_recognition/9f3061aaeed9a8756d2c970f5dfe066617a8281d/examples/obama2.jpg) |
| `album/` | [trip-01.jpg](https://raw.githubusercontent.com/ageitgey/face_recognition/9f3061aaeed9a8756d2c970f5dfe066617a8281d/examples/knn_examples/test/obama1.jpg) · [trip-02.jpg](https://raw.githubusercontent.com/ageitgey/face_recognition/9f3061aaeed9a8756d2c970f5dfe066617a8281d/examples/knn_examples/test/obama_and_biden.jpg) · [group.jpg](https://raw.githubusercontent.com/NathanVong/SoloCrop/v0.9.0/docs/gallery/six/album/group.jpg) |

```sh
solocrop -i album -r refs -bR -o picks
```

```text
Saved 2, skipped 1, errors 0 / 已輸出 2 張，略過 1 張，錯誤 0 張
```

開啟 `picks/review.html`，比較[近照裁圖](gallery/cross-photo/portrait.png)和[保留舉高手臂的裁圖](gallery/cross-photo/group.png)。六人合照中沒有目標人物，程式應略過該圖。第二張 PNG 在遮去旁人的位置留下透明空隙，人物腰旁仍看得到另一人的手，說明局部遮擋仍可能留下旁人的一小部分。[相片來源](https://github.com/ageitgey/face_recognition/tree/9f3061aaeed9a8756d2c970f5dfe066617a8281d/examples) · [來源專案授權](gallery/cross-photo/face_recognition-LICENSE.txt)

### 相簿內有多個子資料夾

1. 把第 3 步的 `trip-01.jpg` 放進 `album/day-1/`，把 `trip-02.jpg` 放進 `album/day-2/`。把兩個檔案分別改名為 `001.jpg`。
2. 在原本的 `-bR` 加入 `-s`。以下指令會掃描相簿及其子資料夾，所有參考照仍放在 `refs/` 的第一層。

```sh
solocrop -i album -r refs -bsR -o all-picks
```

3. 打開 `all-picks/review.html`，按相對路徑辨認同名相片。兩張都配對成功時，裁圖會分別儲存為 `all-picks/day-1/001.jpg.png` 和 `all-picks/day-2/001.jpg.png`。
4. 加入新相片後再執行同一條指令。SoloCrop 保留已有輸出，並重試所有未有輸出的相片，包括上次沒有配對的相片。若每張相片都有輸出檔，就會略過模型載入。核對頁會把已有裁圖標為「現有輸出」。

`-s` 會略過符號連結、目前的輸出資料夾及用 `-r` 指定的參考資料夾。請把其他輸出資料夾放在相簿外。程式按路徑辨認已有裁圖，不會重新檢查內容。更換人物、裁切設定或原始檔後，請用新的 `-o` 資料夾。終端機的略過數目包含現有輸出。

## 4. 逐張指定參考照，或使用含空格的路徑

使用基本版時，每張參考照都應只有一張清晰臉孔。每加一張參考照就多用一次 `-r`。省略 `-o` 時，裁圖會存到 `album/solocrop-output/`。

```sh
solocrop -i album -r refs/front.jpg -r refs/side.jpg
```

如果把輸入資料夾命名為 `My Photos`，請用引號包住路徑。預設模式會以原圖格式儲存矩形裁圖。

```sh
solocrop -i "My Photos" -r refs/front.jpg -o "My Picks"
```

## 5. 選擇背景處理方式

使用第 2 步的檔案。`-g` 保留場景並遮去已偵測的旁人，`-c` 則移除背景。兩種模式都需要可偵測的臉孔，請分開執行。

```sh
solocrop -i gallery-album -r standing.png -gR -o group
solocrop -i gallery-album -r standing.png -cR -o cutouts
```

比較 `group/group.jpg.png` 和 `cutouts/group.jpg.png`。人物重疊處可能留下透明空隙。三種 PNG 模式 `-b`、`-g` 和 `-c` 每次只可選一種。

## 6. 調整留白和臉孔比對

重新執行第 2 步，用 `-p 0` 取消額外留白，並用 `-t 0.45` 收緊臉孔比對門檻。比較 `picks-strict/group.jpg` 和首次裁圖。門檻越嚴格，略過的相片可能越多。

```sh
solocrop -i gallery-album -r standing.png -p 0 -t 0.45 -o picks-strict
```

`-p` 指每邊的留白比例，預設為 `0.04`。`-t` 預設為 `0.52`，控制主要臉孔模型的距離上限。調低數值也會收緊 SFace 補充比對的門檻。`-b` 的全身比對另有判定條件。如只想靠臉孔判定，請省略 `-b`。

## 排解問題

| 訊息 | 建議做法 |
| --- | --- |
| `沒有相符臉孔` | 換用更清晰的臉部近照，或多加一張其他角度的相片。 |
| `參考照須有一張可辨識的臉孔` | 把每張參考照裁至只剩一張臉。 |
| `找不到可信的人物配對` | 加入同一活動的清晰全身照，確認有使用 `-b`。 |
| `資料夾沒有可處理的相片` | 檢查副檔名。相片位於子資料夾時，請加上 `-s`。 |
| `輸出檔為空` | 檢查寫入過程有沒有中斷。把空檔移走後重試，或用 `-o` 指定另一個資料夾。 |
| `輸出檔已存在` | 用 `-o` 指定另一個資料夾。已有裁圖會保留。 |

模型檔案預設快取於 `~/.solocrop/models`，可用 `-m DIR` 更改位置。完整版首次使用 PNG 模式時會下載 Mask R-CNN 權重（約 177 MiB）。`-b` 還會下載 OSNet（約 8 MiB），並按需要下載 SFace（約 37 MiB）。每個模型下載並驗證後即可離線使用。[完整選項](../README.zh-Hant.md#cli-選項)
