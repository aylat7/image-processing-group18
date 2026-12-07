# ASL Alphabet Recognition: HOG + SVM vs. ResNet18
CP467 Image Processing & Recognition · Group 18

We classify the 26 ASL letters from single hand images. The project compares a classical pipeline
(HOG features + linear SVM) with a fine-tuned ResNet18 CNN on accuracy, errors and speed, using the
public dataset and a separate participant-disjoint ASL-HG crop dataset.
J and Z use the held end pose of each letter.

**Train on Google Colab → export weights → run the webcam app locally.**

## Results so far
Dataset test split (1,872 images, 72 per letter). Settings were chosen on the validation split only.

| Model | Test accuracy | Test macro-F1 | 24 static letters |
|---|---|---|---|
| HOG + linear SVM (C = 0.1) | 0.723 | 0.717 | 72.0% |
| ResNet18 (fine-tuned) | 0.969 | 0.969 | 97.3% |

When the two models disagree, ResNet18 is right 97% of the time (475 of 490 images): it corrects
475 of HOG + SVM's 518 errors and adds only 15 of its own.

### External test: 1,300 ASL-HG images, both models
1,300 images from a second public dataset ([ASL-HG](https://doi.org/10.17632/j4y5w2c8w9.1): 10 signers,
50 per letter), used **as provided, without cropping**, and never used for training or tuning.

| Model | Accuracy | Macro-F1 | 24 static letters | J and Z |
|---|---|---|---|---|
| HOG + linear SVM | 5.5% | 0.052 | 5.9% | 1.0% |
| ResNet18 | 55.8% | 0.513 | 60.4% | 0.0% |

ResNet18 transfers far better; HOG + SVM falls to near chance (3.8%). The hands are smaller and framed
differently from the training photos, which is the main cause of the drop. Lighting and background
vary together with the signer, so the per-condition results do not isolate their effect. Full tables
(by condition, by signer, top confusions) are in [`notebooks/4_compare.ipynb`](notebooks/4_compare.ipynb).

### CPU time per image
One image at a time over 300 test images (Apple MacBook Air, arm64, 4 PyTorch threads).

| Model | Preprocessing | Inference | Total | Images / s |
|---|---|---|---|---|
| HOG + linear SVM | 1.07 ms | 0.09 ms | 1.16 ms | 862 |
| ResNet18 | 2.02 ms | 17.49 ms | 19.51 ms | 51 |

### HOG V2: separate ASL-HG reserved test

The V2 model scored **86.54% accuracy (900/1,040)** and **0.8557 macro-F1**, compared with 51.25% for the original tuned RBF model on the same reserved images. Validation accuracy was 80.77%. Training, validation and test participants were separate; the model was frozen before test release.

These are offline external images. New webcam trials and V2 app integration were skipped. V2 specializes in padded_close crops and scored 31.52% on the original public validation set; keep the original models for the original comparison above.

- [Executed HOG notebook](notebooks/2_hog_svm.ipynb)
- [V2 settings, data and reproduction](docs/HOG_V2.md)
- [Predictions, confusion matrices and audits](results/hog_v2/)
- Frozen V2 model on Drive (available from the team’s shared Drive)
- Full model and results handoff (available from the team’s shared Drive)

Download the model to `models/hog_svm_v2_padded_close.joblib`, install `requirements-hog-v2.txt`, then run `python hog_v2.py prepared_crop.png --model models/hog_svm_v2_padded_close.joblib`. Input must contain the full hand with a 5% margin, aspect ratio preserved, centered on white 300 × 300 padding.

## Team
| Member | Role |
|---|---|
| Ayla Topuz | Setup & Webcam App |
| Ryan Tran | Dataset Prep & HOG + SVM |
| Amrit Arora | ResNet18 (CNN) |
| Sushant Sah | Webcam Data Collection |
| Roneet Topiwala | Evaluation & Report |

## Structure
```
├── common.py              # class list, settings, preprocessing. Used by EVERYTHING
├── requirements.txt
├── notebooks/             # run on Colab
│   ├── 1_prepare_data.ipynb   # inspect dataset, make subset + splits
│   ├── 2_hog_svm.ipynb        # HOG baseline + V2 results
│   ├── 3_resnet18.ipynb       # ResNet18 fine-tuning
│   └── 4_compare.ipynb        # both models: dataset test, external test, timing
├── app/                   # run locally
│   ├── capture.py             # collect + label our own webcam images
│   ├── webcam_app.py          # live demo
│   ├── predictors.py          # loads both models (used by the app and the benchmark)
│   └── benchmark.py           # CPU time per image for both models
├── scripts/               # HOG V2 training and evaluation (see docs/HOG_V2.md)
├── docs/                  # HOG V2 documentation
├── models/                # hog_svm.joblib, resnet18.pt (from Drive, not in git)
├── results/               # figures and tables for the reports
│   ├── compare/               # 4_compare outputs: metrics, confusions, agreement, timing
│   └── figures/               # report figures (dataset samples, preprocessing)
└── data/                  # images on Google Drive, not in git (see data/README.md)
```

## How to run

### What each part does
| Step | Run | Where | Output |
|---|---|---|---|
| Inspect data, make splits | `notebooks/1_prepare_data.ipynb` | Colab or local | `data/splits/*.csv` |
| View HOG results | `notebooks/2_hog_svm.ipynb` | local or Colab | Recorded V2 outputs |
| Train HOG + SVM V2 | `scripts/train_hog_v2.py` (see `docs/HOG_V2.md`) | local | New frozen experiment |
| Train ResNet18 | `notebooks/3_resnet18.ipynb` (T4 GPU) | Colab | `models/resnet18.pt` |
| Record webcam images | `python app/capture.py ...` | local | `data/webcam_train/`, `data/webcam_test/` |
| Live demo | `python app/webcam_app.py` | local | — |
| CPU timing | `python app/benchmark.py` | local | `results/timing/` |
| Compare both models | `notebooks/4_compare.ipynb` | Colab or local | `results/compare/` |

The trained models are on the shared Drive, not in git. Download them into `models/` before running the app.

### Option A: Google Colab (training)
One-time setup:
1. Get access to the shared Google Drive folder **`image-processing-group18`**. It contains `asl_raw.zip`.
2. In Google Drive, right-click that folder → **Organize → Add shortcut → My Drive**.
   (The notebooks look for it at `/content/drive/MyDrive/image-processing-group18`.)

Every time:
1. Go to [colab.research.google.com](https://colab.research.google.com) → **File → Open notebook → GitHub** → enter `aylat7/image-processing-group18` → pick a notebook.
2. For `3_resnet18.ipynb`: **Runtime → Change runtime type → T4 GPU**.
3. **Runtime → Run all**, and allow Google Drive access when asked.

The first cell does everything else: mounts Drive, clones/pulls this repo, installs the pinned packages
and unzips the dataset to Colab's local disk.

> **Private repo?** Colab can't clone it without a token. Create a GitHub personal access token
> (Settings → Developer settings → Tokens, read access to this repo) and in the setup cell change the
> URL to `https://<TOKEN>@github.com/aylat7/image-processing-group18.git`. **Don't commit your token.**

> **Saving work from Colab:** changes made in Colab are lost when the session ends. Use
> **File → Save a copy in GitHub**, or download the notebook and commit it locally.

### Option B: Local (webcam app, quick checks)
One-time setup:
```bash
git clone git@github.com:aylat7/image-processing-group18.git
cd image-processing-group18
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt jupyter
```
Then get the dataset into `data/raw/asl_raw/`. Either download `asl_raw.zip` from the shared Drive and run
`unzip asl_raw.zip -d data/raw`, or follow `data/README.md` to extract it from the original Mendeley download.
You should end up with `data/raw/asl_raw/A/A_1.jpg`, and so on.

Every time:
```bash
cd image-processing-group18
source .venv/bin/activate
jupyter notebook                   # opens in your browser → notebooks/ → open one → Run → Run All Cells
```
Or in **VS Code**: open the folder, open a notebook, **Select Kernel → `.venv`**, then **Run All**.

### Webcam app
Put your hand inside the green box so it fills it. Runs whichever models are in `models/`.
```bash
python app/webcam_app.py                 # both models side by side
python app/webcam_app.py --model cnn     # one model
python app/webcam_app.py --camera 1      # if the wrong camera opens
```
The preview is mirrored like a selfie, but the models see the camera's own (unmirrored) view,
because the dataset photos are unmirrored. `capture.py` saves crops the same way.

Keys: **1** HOG + SVM · **2** ResNet18 · **B** both · **M** show the models a mirrored crop (comparison only) ·
**P** pause · **S** screenshot to `results/figures/` · **ESC** quit.
HOG + SVM shows a score, not a probability, because the linear SVM is not calibrated.
On macOS, allow camera access for Terminal / VS Code in System Settings → Privacy & Security → Camera.

### CPU timing
Needs the dataset in `data/raw/asl_raw/` (see above).
```bash
python app/benchmark.py --tag <your_laptop>    # 300 test images, one at a time
```
Writes `results/timing/cpu_timing_<tag>.json` (summary + machine info) and `.csv` (every image).
Run both models on the same laptop so the times are comparable.

### Compare both models (`4_compare.ipynb`)
Runs the two trained models on the dataset test split and the 1,300-image external test, and builds
the timing and summary tables. Outputs go to `results/compare/`.

| | Models read from | External test images read from |
|---|---|---|
| Colab | shared Drive `image-processing-group18/models/` | shared Drive `image-processing-group18/external_test_candidates/` |
| Local | `models/` | `data/external_test/` (unzip the Drive folder there, so `data/external_test/labels.csv` exists) |

On Colab, pick **Runtime → Change runtime type → T4 GPU** first: ResNet18 then runs on the GPU
(results are identical, only faster). Run time is about 10 minutes, mostly reading the external
images from Drive. CPU speed is measured separately by `app/benchmark.py`; every
`results/timing/cpu_timing_*.json` is added to the timing table automatically.

If the setup cell fails at `git pull`, Colab's copy of the repo is out of date: run
`!rm -rf /content/image-processing-group18` and **Run all** again.

## Rules
1. Original-model preprocessing goes through `common.py`. V2 uses its saved `image_spec` through `hog_v2.py` and the optional `hog_v2_app.py` adapter.
2. The original model comparison uses the same CSVs in `data/splits/`. The separate V2 experiment uses Sushant's fixed participant splits.
3. `data/webcam_test/` is **never** used for training or tuning.
4. Colab: save checkpoints to Drive every epoch; sessions time out.
5. Don't change settings in `common.py` without telling the group, because both models must be retrained after a change.

