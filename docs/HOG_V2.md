# Ryan Tran: HOG + SVM V2

The model was selected using training and validation only, then frozen before opening the reserved test ZIP. All 1,040 reserved images were evaluated. No model settings changed after the test was opened.

| Model | Reserved accuracy | Correct / 1,040 | Macro-F1 | Static-24 accuracy |
|---|---:|---:|---:|---:|
| Original linear SVM | 44.90% | 467 | 0.4217 | 48.65% |
| Original tuned RBF SVM | 51.25% | 533 | 0.4821 | 55.52% |
| Earlier 104-image pilot adaptation | 75.38% | 784 | 0.7472 | 79.58% |
| New V2 model | 86.54% | 900 | 0.8557 | 88.96% |

The V2 model changes reserved accuracy by +35.29 percentage points relative to the original tuned RBF model on exactly the same images.

## Validation and selection

Validation accuracy increased from 53.17% for the original tuned model to 80.77%; macro-F1 increased from 0.5098 to 0.7989. We evaluated 22 distinct configurations, including the frozen reference. Selection used validation macro-F1, then accuracy for ties, with declaration order resolving remaining ties.

The selected model uses 96 x 96 grayscale inputs, square-root intensity transformation inside HOG, 9 orientation bins, 12 x 12 cells and 3 x 3 blocks with L2-Hys normalization (2,916 features). The RBF SVM uses C=10 and a gamma multiplier of 0.25 relative to training-feature scale.
The fitted numeric gamma is 0.01150303334. No fitted feature scaler was selected.

The selected model was fitted on 3,120 external TRAIN sources, plus one deterministic augmented view per source (6,240 feature rows). Augmentations use small rotations, scale changes or translations with white fill; they never mirror a hand. Original-data mixtures and CLAHE/scaling alternatives scored lower and were not selected. Validation images and labels were never included in fitting. The original public-data model remains unchanged.

## Fixed splits

| Split | Images | People |
|---|---:|---|
| Training | 3,120 | P1, P3, P5, P6, P7, P10 |
| Validation | 1,040 | P8, P9 |
| Reserved test | 1,040 | P2, P4 |

All split sizes, class IDs, image dimensions, image hashes and source-hash disjointness were checked. Every reserved source was checked against the earlier 1,300-candidate evaluation; no source hashes overlapped. Known P5/P6 I/V records are absent from training. All four reference/selected models used the same reserved images and label order.

## Reserved-person breakdown

| Person | Images | V2 accuracy | Macro-F1 |
|---|---:|---:|---:|
| P2 | 520 | 85.38% | 0.8157 |
| P4 | 520 | 87.69% | 0.8468 |

Held-pose J/Z accuracy is 57.50% on 80 images. These are still poses, not recognition of the full J/Z motion.

The reserved group contains only two people. Images within a person/letter are correlated. Test scenes are mostly plain and do not form a controlled lighting-by-background experiment. Source-folder labels have not been independently certified by an expert signer. These are ASL-HG external images, not new group webcam recordings.

## Original-dataset regression check

The selected external-data model scored 31.52% accuracy and 0.3093 macro-F1 on all 1872 original validation images. The original tuned model's saved validation accuracy was 80.50%. This regression check was measured after selection and did not determine the winner. The original public test set was not used for this V2 search.

## Use the model

Download the frozen V2 model (available from the team’s shared Drive) to `models/hog_svm_v2_padded_close.joblib`. From the repository root:

```powershell
pip install -r requirements-hog-v2.txt
python hog_v2.py path/to/prepared_hand_crop.png --model models/hog_svm_v2_padded_close.joblib
```

Input must follow padded_close_5pct_v1: full hand with a 5% margin, original aspect ratio preserved, centered on a white 300 x 300 canvas. The script does not automatically find a hand or crop a raw webcam frame. It returns the letter and top three SVM margins; margins are not calibrated probabilities.

The input resolution and square-root transform differ from the old default HOG preprocessing. Do not load this artifact through the old default prepare() method. To use the existing app interface, place hog_v2.py and hog_v2_app.py in the repository root and instantiate:

```python
from hog_v2_app import HogV2
model = HogV2("models/hog_svm_v2_padded_close.joblib")
result = model.predict(prepared_crop_bgr)
```

This adapter is included and checked against real reserved images. It does not change common.py or overwrite the original model. Matching webcam hand cropping remains necessary; offline external accuracy is not a claim of webcam accuracy.

## Evidence and reproduction

results/ contains the full validation search, individual predictions for every reserved image/model, per-letter metrics, confusion matrices, selected examples, split audits, freeze/release receipts, original-validation regression predictions, CPU timing and verification records. The notebook displays the recorded results without rerunning tuning or the reserved evaluation.

### Reproduce independently

The published receipts and outputs describe the completed run. Do not rerun selection after inspecting the reserved results. A fresh reproduction must retain the fixed splits and use a new output folder; the scripts refuse existing freeze/test-release receipts.

Download the train/validation ZIP (available from the team’s shared Drive), extract its `aslhg_padded_close_v2` directory to `data/`, and obtain `asl_raw.zip` from the shared Drive. The historical reference artifacts are in the original HOG handoff (available from the team’s shared Drive). Put the original tuned RBF artifact at `results/hog_svm_tuned/model.joblib` (or pass `--reference`). The committed original protocol and labels support the reference and overlap checks. Source images, fitted models and caches stay out of git.

```bash
python scripts/train_hog_v2.py --train-zip /path/to/ASLHG_padded_close_V2_TRAIN_VAL.zip --original-zip /path/to/asl_raw.zip --output runs/v2-reproduction
```

Only after that run writes `FROZEN.json`, evaluate once with the reserved ZIP (available from the team’s shared Drive), the original linear artifact in `models/hog_svm.joblib`, and the pilot model from the earlier handoff:

```bash
python scripts/evaluate_hog_v2.py --test-zip /path/to/ASLHG_padded_close_V2_TEST_KEEP_UNOPENED.zip --original-zip /path/to/asl_raw.zip --pilot-model /path/to/pilot/model.joblib --output runs/v2-reproduction
```

Both commands accept `--data` for a different extracted dataset directory and `--reference` for the tuned reference model. The evaluator writes predictions, audits, figures and timing without fitting. The original baseline pipeline is also available in `scripts/hog_svm.py`.

The full completed V2 handoff (available from the team’s shared Drive) includes the frozen model and original executed source. The committed scripts preserve the same experiment with configurable paths. `notebooks/2_hog_svm.ipynb` displays the recorded outputs and is safe to run without images or model downloads.

ASL-HG attribution: Pranto et al. (2025), Mendeley Data V1, DOI 10.17632/j4y5w2c8w9.1, CC BY 4.0. Original public dataset: Mendeley ASL Alphabet Gestures V2, DOI 10.17632/48dg9vhmyk.2. Sushant supplied the crop policy and fixed participant split.

Frozen model SHA256: 6b002a1272eaa4f7fa687faacc662018e2b813bc4dc802f92431a1010f8a3045
