# SoloCrop command-line guide

[English](usage.md) · [繁體中文](usage.zh-Hant.md) · [Project README](../README.md)

Start with the included six-person photo. Then use the same commands with your own album.

## Set up your terminal

1. Open Terminal on macOS or Linux, or PowerShell on Windows. Download the project with Git and move into its folder.

   ```sh
   git clone https://github.com/NathanVong/SoloCrop.git
   cd SoloCrop
   ```

   If you already downloaded the project, open your terminal in that folder instead. The commands below use paths relative to this folder.

2. With 64-bit Python 3.12 installed, create a virtual environment and install SoloCrop.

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

   If PowerShell blocks the activation script, replace the leading `solocrop` in each command below with `.\.venv\Scripts\solocrop.exe`.

3. Check that the installed command displays its help. If you open a new terminal later, return to the project folder and activate the environment again.

   ```sh
   solocrop --help
   ```

## Example 1 · Crop the included photo

1. Use the included album folder as the first argument. It contains one file, `group.jpg`. Use `-r` to select the reference photo of the seated person and `-o` to name the output folder.

   ```sh
   solocrop docs/gallery/six/album -r docs/gallery/six/left.png -o picks-seated
   ```

   The first crop run downloads about 49 MiB of models and checks their file hashes. Later runs can use the cached models offline.

2. Look for the following summary in the terminal.

   ```text
   Saved 1, skipped 0, errors 0 / 已輸出 1 張，略過 0 張，錯誤 0 張
   ```

3. From the project folder, open `picks-seated/group.jpg` and compare it with the original. SoloCrop keeps the original photo and writes the crop under the same filename in the output folder. [Original](gallery/six/album/group.jpg) · [Expected crop](gallery/six/left/group.jpg)

## Example 2 · Pick a different person

1. Keep the same album. Replace the reference with `standing.png` and use a new output folder so you can keep both crops.

   ```sh
   solocrop docs/gallery/six/album -r docs/gallery/six/standing.png -o picks-standing
   ```

2. Open `picks-standing/group.jpg` and compare it with `picks-seated/group.jpg`. SoloCrop uses one reference per command, so run once per person to create separate sets of crops. [Expected standing crop](gallery/six/standing/group.jpg)

## Example 3 · Process your own album

1. For this example, create an album folder called `My Photos` inside the project folder and copy in a few JPEG, PNG, or static WebP photos. Put a separate portrait called `reference.jpg` in the project folder. Choose a clear portrait with one visible face.

   ```text
   SoloCrop/
   ├── My Photos/
   │   ├── trip-01.jpg
   │   └── trip-02.png
   └── reference.jpg
   ```

2. Run the command below. Change the names in quotes if you used different paths. Quotes keep a path such as `My Photos` together as a single argument. SoloCrop scans the files directly inside that folder.

   ```sh
   solocrop "My Photos" -r "reference.jpg" -o "My Picks"
   ```

3. Check `My Picks/` for the crops. For example, if `trip-01.jpg` matches and can be cropped, its result appears as `My Picks/trip-01.jpg`. Read each `Skipped` or `Error` line for the filename and reason.

4. To use the default output location instead, omit `-o`. This command writes crops to `My Photos/solocrop-output/`.

   ```sh
   solocrop "My Photos" -r "reference.jpg"
   ```

## Example 4 · Try a tighter crop and stricter match

1. Run the bundled standing-person example again with no extra padding and a lower face distance threshold.

   ```sh
   solocrop docs/gallery/six/album -r docs/gallery/six/standing.png --padding 0 --threshold 0.45 -o picks-strict
   ```

2. Compare `picks-strict/group.jpg` with `picks-standing/group.jpg`. The default padding is `0.04`, which requests a 4% margin per side where space allows. A padding of `0` removes that extra margin. The default face threshold is `0.52`. Lowering it to `0.45` requires a closer match and can skip more photos.
3. When testing other settings, choose a fresh `-o` folder. SoloCrop skips a file if a crop with that filename is already there.

## Example 5 · Match the same person from several photos

1. Choose a few photos of one person, such as a front view and a slight side view. Use photos with one clear, detectable face each.
2. Pass one `-r` for each photo. Use a new output folder so you can compare the results with example 3.

   ```sh
   solocrop "My Photos" -r "front.jpg" -r "angle.jpg" -o "My Picks Multi"
   ```

3. If your references are together in `My References`, pass the folder path instead. SoloCrop reads supported photos directly inside that folder.

   ```sh
   solocrop "My Photos" -r "My References" -o "My Picks Folder"
   ```

4. Open the chosen output folder to review the crops. SoloCrop uses the reference set to find one person. If a reference has no unique detectable face, the terminal names the file so you can replace it and retry.

## Example 6 · Export the selected person as a transparent PNG

1. Install the optional cutout dependencies first. [Cutout installation](../README.md#transparent-cutouts)
2. Add `--cutout` to the reference-folder command in example 5 and choose a separate output folder.

   ```sh
   solocrop "My Photos" -r "My References" --cutout -o "My Cutouts"
   ```

3. Check the outputs in `My Cutouts`. A match in `trip-01.jpg` saves as `trip-01.jpg.png`. Keeping the input extension in the name keeps same-stem JPEG and PNG photos separate.

## Read the result

| Message | What to check |
| --- | --- |
| `No matching face` | Try a clearer reference of the same person. The target also needs a detectable face in the album photo. |
| `Expected one reference face` | Use a portrait with one face, or crop the reference photo around the intended person's face first. |
| `No supported photos found` | Check the files directly inside the album folder. Move a few supported photos there if they are in subfolders. |
| `Output already exists` | Look for the existing crop, or rerun with a new `-o` folder to compare results. |

Run `solocrop --help` for the full list of arguments. [CLI options](../README.md#cli-options)

## Keep the scene in a group photo

1. Put two or more solo portraits of the same person in `reference-photos/` and the group photos in `album/`.
2. Run the following commands from the project root in your active virtual environment.
3. Open the PNGs in `picks/`. Transparent areas show where bystanders were removed. The background stays visible. If a reference set contains a portrait with zero or multiple detected faces, the CLI lists it and continues with the usable portraits. It stops if none are usable.

```sh
python -m pip install ".[cutout]"
solocrop "./album" -r "./reference-photos" --group-crop -o "./picks"
```

## Add full-body references alongside face portraits

`--reid` matches faces and uses OSNet for body appearance when face evidence is insufficient. Supply one clear face portrait and one or two photos that show the same person's visible body. Appearance matching compares OSNet features with and without the background, also checking an upside-down view and the colors inside the person mask. It works best within an event when clothing is similar. A crop selected by body appearance has a transparent background.

Run the following from the project root in your active Python environment. The PNG uses the person mask to remove detected bystanders. When two close-up portraits are available, a second face model can check rotated views if the first face match fails. SoloCrop downloads and verifies the OSNet weights (about 8 MiB) and loads the SFace weights on demand (about 37 MiB).

```sh
python -m pip install ".[cutout]"
solocrop "./album" -r "./reference-photos" --reid -o "./picks"
```
