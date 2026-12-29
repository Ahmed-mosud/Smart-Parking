# Smart Parking

Give it one photo of a parking lot and it marks every space free or occupied, then reports the count and the occupancy rate.

A university project by a team of seven. Python, OpenCV, scikit-learn, PyTorch.

## What it does

- Works from a single still frame. No video, no sensors, no per-lot training.
- Finds the vehicles first, then decides each parking space from what falls inside it.
- Labels every space free, occupied or undecided. Undecided spaces are reported separately and never counted as free.
- Compares five methods on the same image: Hybrid, HOG + SVM, CNN 32, MobileNetV2 and YOLOv8n.
- Keeps the space map per camera as a JSON file, so a new lot needs no retraining. A built-in editor draws the map.
- Runs as a desktop app with a Tk viewer, or as a command that writes a PNG and a JSON for each photo.

## How it works

1. **Vehicles.** YOLOv8n in ONNX format, run through OpenCV's DNN module, finds the cars in the frame.
2. **Space map.** Each space is a four-point polygon in a JSON file tied to that camera and image size.
3. **Space decision.** Every space is cropped and classified by HOG + SVM, CNN 32 or MobileNetV2. The Hybrid method combines the vehicle boxes with the classifier scores, so a space is decided by the car inside it, not by the classifier alone.
4. **Occlusion recheck.** When a space is undecided and both classifiers score at least 0.99 for occupied, Hybrid crops the inner 78% of the space and rechecks it. This separates a shadow or a neighbouring car from a real vehicle, and it can still be wrong.
5. **Output.** Green outline for free, red for occupied, no outline for undecided, cyan for vehicles that did not decide a space. One PNG and one JSON with the per-space probabilities.

Occupancy is occupied divided by occupied plus free. Undecided spaces are part of the total but not of the rate. If nothing is decided, the rate reads N/A.

## Results

These are the team's own numbers, measured on held-out days of PKLot. The CSV files behind them are in the project bundle (see below), not in this repository.

| What | Result |
|---|---|
| Hybrid, 15,036 labelled spaces | 14,867 decided and 14,699 correct: 98.87% of decided spaces, 97.76% of all spaces |
| CNN 32, 1,500 PUCPR crops | 1,485 correct |
| 24 full test frames matched to their crops | 1,505 of 1,512 space observations correct, 5 undecided, 1 false free, 1 false occupied |

These are three known cameras from one public dataset. They are not a promise for a new lot.

## Repository layout

```
Smart_Parking_Team.py          the whole program: models, geometry, evaluation and the Tk viewer
Start_Demo.cmd                 Windows: open the interactive viewer
Start_Classic.cmd              Windows: open the single-model comparison viewer
Smart_Parking_Team_Colab.ipynb notebook version, one section per team member
proposed_split.csv             which camera and day went to train, validation and test
slots/wide/*.json              the space maps: polygons per camera and image size
models/                        the trained weights: HOG + SVM, CNN 32, MobileNetV2, YOLOv8n
data/own_samples/              two sample frames, PUCPR and UFPR04
data/full_test/                one sample frame, UFPR05
requirements.txt               Python packages
```

Everything the program needs to run is here: 16 MB of weights and one 1280x720 frame per camera. That is enough to open the viewer, analyse a photo and try the map editor.

## The full dataset and the rest of the photos

The rest of the photos, the labels and the evaluation output are not in this repository. They ship in the project bundle: **https://drive.google.com/drive/folders/1j1c7l1ZCG5jALBLSUj7S7LZkLBc6U6ip**

Copy these into this folder when you want them:

| From the bundle | What it adds |
|---|---|
| `data/gallery/` | the 267 cropped test frames |
| `data/full_test/` | the other 49 full frames |
| `data/references/` | the three camera reference frames |
| `data/camera_index.json` | image digest to camera map |
| `report/` | the output that `audit` and `evaluate` read |

Why they are not here: 320 photos make every clone heavy, and the images belong to PKLot rather than to this project. Without `report/`, the `audit` and `evaluate` commands stop with a missing file, and the gallery and comparison commands have nothing to build from.

## Setup

Python 3.11 or newer. `scikit-learn 1.9.1` is the version the models were trained with and it needs 3.11+.

```
python -m pip install -r requirements.txt
```

Tkinter comes with Python on Windows and macOS. On Debian or Ubuntu: `sudo apt install python3-tk`.

The HOG + SVM weights were saved with scikit-learn 1.9.1. An older scikit-learn still loads them but prints an `InconsistentVersionWarning`.

This runs one analysis and exits, which is the quickest way to see whether the install is complete:

```
python Smart_Parking_Team.py --check
```

## Run

Desktop viewer:

```
python Smart_Parking_Team.py
```

On Windows you can also double-click `Start_Demo.cmd`. It opens on `ufpr04_sunny_2012-12-07_17-12-25.jpg` with its map already loaded. Pick a photo, pick a method, press **Analyze**. **Compare all** runs all five methods on the same photo and map. **Open photo** loads your own image. **Edit spaces** draws a map for a camera the project has not seen.

One photo from the command line, no window:

```
python Smart_Parking_Team.py photo data/own_samples/pucpr_sunny_2012-09-11_15-16-58.jpg --map slots/wide/pucpr.json --out example.png
```

That writes `example.png` and `example.json`. Without `--map`, the program tries to recognise the camera from the bundled reference photos and pick the map itself.

Other commands:

```
python Smart_Parking_Team.py --help          every command
python Smart_Parking_Team.py --team          the section index, works with no packages installed
python Smart_Parking_Team.py --member 4      one member's functions and notes
python Smart_Parking_Team.py audit           check the day split and the bundled files
python Smart_Parking_Team.py evaluate        score the saved decisions against the labels
```

Training needs the team's separate training archive and is not part of this repository.

## A map for a new camera

If the camera already has a map file, **Load map** loads it. Otherwise:

1. Open the photo in the viewer and press **Edit spaces**.
2. Click the four corners of one row of spaces in order, starting with the edge that runs along the row.
3. Enter how many spaces that row holds. The program fills the row and keeps it as a polygon list.
4. Repeat for each row, then check the result before trusting any count. The map is saved as JSON for that image size.

Maps are tied to an image size, so a cropped frame needs its own map.

## Limitations

- Trained and tested on PKLot, three fixed cameras, daytime, still frames. A different camera needs a new map and a check of the geometry, and the accuracy figures do not transfer.
- Shadows, night, rain and heavy occlusion are the known failure cases. The hybrid recheck helps with some of them and misses others.
- A space hidden by a car or a person stays undecided. That is deliberate: the program would rather say unknown than guess.
- Some maps include estimated extra spaces beyond the labelled ones. Those are not part of the accuracy figures.
- Processing time is measured on an image already in memory. It excludes reading the file and drawing the window, and the first run includes loading the weights.
- The notebook is the analysis record and expects the bundle zip. It is not a package.

## Data and credits

- [PKLot](https://web.inf.ufpr.br/vri/databases/parking-lot-database/), the parking lot dataset from UFPR, used under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The split by camera and day is in `proposed_split.csv`.
- P. Almeida, L. S. Oliveira, E. Silva Jr., A. Britto Jr., A. Koerich, "PKLot: A robust dataset for parking lot classification", Expert Systems with Applications 42(11), 4937-4949 (2015).
- YOLOv8n ONNX checkpoint from [webml/yolov8n](https://huggingface.co/webml/yolov8n), [Ultralytics](https://github.com/ultralytics/ultralytics).
- HOG + SVM, CNN 32 and MobileNetV2 were trained by the team on PKLot crops.

## Team

Seven members, one code section each: integration and HOG + SVM, data and splits, preprocessing and augmentation, camera maps and matching, deep learning, vehicle detection, and evaluation. The section index (`--team`) lists them in order. The notebook has the matching section per member.
