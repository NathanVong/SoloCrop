# SoloCrop command-line guide

[English](usage.md) · [繁體中文](usage.zh-Hant.md) · [Project README](../README.md)

Try the included six-person photo first. Then repeat the same steps with a folder of your photos and a few pictures of the person you want to keep.

## Set up your terminal

1. [Install uv](https://docs.astral.sh/uv/getting-started/installation/). Open Terminal on macOS or Linux, or PowerShell on Windows. Go to the folder where you want to work.
2. Choose one install below. The full install supports every example on Linux x64/ARM64, Windows x64 and Apple silicon Macs. Intel Macs can use the basic install.
3. Run `solocrop -V` to check the version and `solocrop -h` to see the options. If the command is missing, run `uv tool update-shell` and reopen the terminal.

### Full install

```sh
uv tool install --python 3.12 --torch-backend cpu "https://github.com/NathanVong/SoloCrop/releases/download/v0.9.0/solocrop_cli-0.9.0-py3-none-any.whl[cutout]"
```

### Basic install

For rectangular face crops and local review, use the smaller install. Examples using `-b`, `-g` or `-c` require the full install.

```sh
uv tool install --python 3.12 "https://github.com/NathanVong/SoloCrop/releases/download/v0.9.0/solocrop_cli-0.9.0-py3-none-any.whl"
```

To upgrade an existing installation, add `--force` after `uv tool install` in the command you chose. Check that `solocrop -V` prints `SoloCrop 0.9.0`.

## 1. Try a photo without preparing files

Run the demo with `-d` and generate a local review with `-R`. Both switches fit in one argument.

```sh
solocrop -dR
```

The first run downloads about 49 MiB of models and verifies the file hashes. In an empty output folder, you should see this final line.

```text
Saved 1, skipped 0, errors 0 / 已輸出 1 張，略過 0 張，錯誤 0 張
```

Open `solocrop-demo/review.html`. It compares the [original](gallery/six/album/group.jpg) with the [seated person's crop](gallery/six/left/group.jpg) saved as `solocrop-demo/group.jpg`. Run `solocrop -dR -o second-demo` to try it again in a fresh directory.

## 2. Choose someone else in the group

Create `gallery-album/` and save [group.jpg](https://raw.githubusercontent.com/NathanVong/SoloCrop/v0.9.0/docs/gallery/six/album/group.jpg) inside it. Save [standing.png](https://raw.githubusercontent.com/NathanVong/SoloCrop/v0.9.0/docs/gallery/six/standing.png) next to the folder. Pass the album with `-i`, the new reference with `-r` and an output directory with `-o`.

```sh
solocrop -i gallery-album -r standing.png -o picks-standing
```

Compare `picks-standing/group.jpg` with the [expected result](gallery/six/standing/group.jpg). For several people, run once per person with a different output folder each time.

## 3. Match one person across your album

1. Copy JPEG, PNG or static WebP files into `album/`. By default, SoloCrop reads the top level of the album.
2. Make a separate `refs/` folder for **one person**. Start with a front portrait and a slight side view. With `-b`, add one or two full-body shots showing the outfit worn at the event.
3. Open the parent folder of `album/` and `refs/` in your terminal. Your files might look like this.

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

Run the face and body matcher with a review page.

```sh
solocrop -i album -r refs -bR -o picks
```

Open `picks/review.html`. If the first photo matched, the crop is `picks/trip-01.jpg.png`. The original extension prevents `trip-01.jpg` and `trip-01.png` from colliding. Uncheck **Saved** and **Existing output** to see skipped files and errors. The page uses absolute paths to local files, so review it before moving the album.

Face matches can work across outfit changes. Body matching works best at the same event. A face-only collection gives `-b` no clothing example to compare against. If the target is hidden or several people look alike, the tool may skip the photo or select the wrong person. Review the results before sharing.

The terminal shows progress such as `[3/48]`. Identical copies of a reference count once. SoloCrop reports unreadable or unusable references and continues if at least one is usable.

### Try the same command on three photos

Use a fresh folder. These reference photos and album photos are different files. Download the five files below and give them the names in the table.

| Folder | Save these files |
| --- | --- |
| `refs/` | [front.jpg](https://raw.githubusercontent.com/ageitgey/face_recognition/9f3061aaeed9a8756d2c970f5dfe066617a8281d/examples/obama.jpg) · [side.jpg](https://raw.githubusercontent.com/ageitgey/face_recognition/9f3061aaeed9a8756d2c970f5dfe066617a8281d/examples/obama2.jpg) |
| `album/` | [trip-01.jpg](https://raw.githubusercontent.com/ageitgey/face_recognition/9f3061aaeed9a8756d2c970f5dfe066617a8281d/examples/knn_examples/test/obama1.jpg) · [trip-02.jpg](https://raw.githubusercontent.com/ageitgey/face_recognition/9f3061aaeed9a8756d2c970f5dfe066617a8281d/examples/knn_examples/test/obama_and_biden.jpg) · [group.jpg](https://raw.githubusercontent.com/NathanVong/SoloCrop/v0.9.0/docs/gallery/six/album/group.jpg) |

```sh
solocrop -i album -r refs -bR -o picks
```

```text
Saved 2, skipped 1, errors 0 / 已輸出 2 張，略過 1 張，錯誤 0 張
```

Open `picks/review.html` and compare [the close-up](gallery/cross-photo/portrait.png) and [the crop with a raised arm](gallery/cross-photo/group.png). The six-person photo should be skipped because the target is absent. The second PNG contains transparent gaps where bystanders were masked. The hand at the subject’s waist shows how a small part of someone else can remain. [Photo sources](https://github.com/ageitgey/face_recognition/tree/9f3061aaeed9a8756d2c970f5dfe066617a8281d/examples) · [Source repository license](gallery/cross-photo/face_recognition-LICENSE.txt)

### Albums with subfolders

1. Put `trip-01.jpg` from step 3 in `album/day-1/` and `trip-02.jpg` in `album/day-2/`. Rename each file to `001.jpg`.
2. Add `-s` to `-bR`. This scans the album and its subfolders. Keep the reference photos directly in `refs/`.

```sh
solocrop -i album -r refs -bsR -o all-picks
```

3. Open `all-picks/review.html`. Relative paths distinguish files with the same name. If both photos match, the crops are `all-picks/day-1/001.jpg.png` and `all-picks/day-2/001.jpg.png`.
4. Add photos and repeat the command. SoloCrop keeps existing outputs and retries every photo without an output, including earlier misses. If every photo already has an output, model loading is skipped. The review labels earlier crops **Existing output**.

`-s` skips symbolic links, the current output folder and any reference folders passed with `-r`. Keep other output folders outside the album. SoloCrop identifies previous crops by path without checking their contents. Use a fresh `-o` folder after changing the person, crop settings or source files. The terminal includes existing outputs in its skipped count.

## 4. Use individual references or paths with spaces

For the basic install, select portraits with one clear face each. Repeat `-r` for each reference. Without `-o`, crops go into `album/solocrop-output/`.

```sh
solocrop -i album -r refs/front.jpg -r refs/side.jpg
```

If you name the input folder `My Photos`, keep it in quotes. The default mode saves rectangular crops in their original format.

```sh
solocrop -i "My Photos" -r refs/front.jpg -o "My Picks"
```

## 5. Choose the background

Use the files from step 2. `-g` keeps the scene and masks detected bystanders. `-c` removes the background. Both modes require a detectable face. Run them separately.

```sh
solocrop -i gallery-album -r standing.png -gR -o group
solocrop -i gallery-album -r standing.png -cR -o cutouts
```

Compare `group/group.jpg.png` with `cutouts/group.jpg.png`. Overlapping people can leave transparent gaps. The PNG modes `-b`, `-g` and `-c` are mutually exclusive.

## 6. Adjust the crop and face match

Rerun step 2 with `-p 0` for no added padding and `-t 0.45` for a stricter face match. Compare `picks-strict/group.jpg` with your first crop. A stricter threshold can skip more photos.

```sh
solocrop -i gallery-album -r standing.png -p 0 -t 0.45 -o picks-strict
```

`-p` is a fraction per side and defaults to `0.04`. `-t` defaults to `0.52` and controls the primary face distance. A lower value also makes the SFace fallback stricter. Body matching in `-b` has separate criteria. For a face-only decision, leave off `-b`.

## Troubleshooting

| Message | What to try |
| --- | --- |
| `No matching face` | Try a sharper portrait or add a different angle. |
| `Expected one reference face` | Crop each reference around a single face. |
| `No confident person match` | Add a clear full-body reference from the same event and check `-b`. |
| `No supported photos found` | Check the file extensions. Add `-s` if the photos are in subfolders. |
| `Empty output file` | Check for an interrupted write. Move the empty file aside before retrying, or choose another `-o` folder. |
| `Output already exists` | Use a new `-o` folder. Existing crops are never replaced. |

Model files are cached under `~/.solocrop/models`. Use `-m DIR` to change the location. The full install downloads Mask R-CNN weights on first use of a PNG mode (about 177 MiB). `-b` also downloads OSNet (about 8 MiB) and can download SFace on demand (about 37 MiB). Each model can be used offline after it has been downloaded and verified. [All flags](../README.md#cli-options)
