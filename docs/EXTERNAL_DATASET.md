# External ASL-HG dataset preparation

Sushant prepared a fixed 5,200-image A-Z subset from the ASL-HG raw images.
Publisher letter labels are retained; they have not been independently certified
by an expert signer. These are external public images, not group webcam photos.

Source: Pranto et al. (2025), *ASL-HG: American Sign Language Hand Gesture Image
Dataset*, Mendeley Data V1, DOI [10.17632/j4y5w2c8w9.1](https://data.mendeley.com/datasets/j4y5w2c8w9/1),
licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The subset, crops and splits are modifications by CP467 Group 18.

## Dataset

| Split | Images | Per letter | Participants |
|---|---:|---:|---|
| Train | 3,120 | 120 | P1, P3, P5, P6, P7, P10 |
| Validation | 1,040 | 40 | P8, P9 |
| Test | 1,040 | 40 | P2, P4 |

The publisher's processed crops locate the hand rectangle in each raw image.
Crops add a 5% margin per side, rounded outwards and clamped to image boundaries.
Aspect ratio and background pixels are retained, with white padding to 300x300
PNG. Enlargement uses cubic interpolation; reduction uses area interpolation.
There is no mirroring, rotation or colour adjustment.

Pilot participants are training-only. Selection used quality, framing and
sequence spacing, without model predictions. Duplicates, unreliable matches and
ambiguous P5/P6 I/V records were excluded. Test sources do not overlap the earlier
1,300 candidates. Frames remain correlated, and test backgrounds are mostly
plain. `source_scene_group` is a coarse descriptor, not a verified condition label.

## Files in GitHub

`data/aslhg_padded_close_v2/` contains:

- `splits/train.csv`, `val.csv`, `test.csv`: exact membership, labels,
  participants, source/output hashes and crop-policy IDs used in the V2 run.
- `label_map.json`: the shared A=0 through Z=25 class order.
- `crops.csv`: final raw-image crop coordinates, keyed by output image path.
  Coordinates are left/top inclusive and right/bottom exclusive, including margin.
- `source.json`: attribution, format, metadata hashes and encoder details.

Images and ZIPs stay on Drive; audits and previews stay local. Original-public-data
splits in `data/splits/` are separate and unchanged.

## Drive archives

Extract `external_train.zip` and `external_validation.zip` together. They merge
under `external/`; pass that directory to the V2 scripts with `--data`.
`external_test.zip` uses the same layout. Original archives merge under `original/`.

Image bytes and CSVs match the earlier `ASLHG_padded_close_V2_*` handoff. Archive
names, roots and ZIP hashes differ. Keep historical receipts unchanged; commands
in [HOG_V2.md](HOG_V2.md) use the earlier combined handoff.

## Rebuild or verify

Use the project's OpenCV and NumPy dependencies. `--source` must contain raw paths
such as `A/P1_A_4.jpg`. From the repository root:

```bash
python scripts/prepare_external_dataset.py --source /path/to/asl_dataset --output /path/to/rebuilt_external
```

The default builds train and validation. Add `--splits train val test` to include
test explicitly. All source/output hashes and dimensions are checked; different
existing files are never overwritten. Encoder details are in `source.json`.
Verify downloaded or rebuilt images without writing:

```bash
python scripts/prepare_external_dataset.py --output /path/to/external --verify-only --splits train val test
```

This utility does not train or evaluate models. Ryan's reserved test has already
been evaluated; rebuilding it does not create an unseen test set. Fit on train,
tune on validation, and retain the published results in [HOG_V2.md](HOG_V2.md).
