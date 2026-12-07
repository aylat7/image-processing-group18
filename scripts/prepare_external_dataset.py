"""Recreate or verify the fixed ASL-HG padded_close V2 dataset."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np


METADATA_DIR = Path(__file__).resolve().parents[1] / "data/aslhg_padded_close_v2"
PEOPLE = {
    "train": {"P1", "P3", "P5", "P6", "P7", "P10"},
    "val": {"P8", "P9"},
    "test": {"P2", "P4"},
}
COUNTS = {"train": 3120, "val": 1040, "test": 1040}
LETTERS = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def contained(root, relative):
    path = Path(relative)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"Invalid relative path: {relative}")
    resolved = (root / path).resolve()
    if not resolved.is_relative_to(root.resolve()):
        raise ValueError(f"Path leaves dataset root: {relative}")
    return resolved


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def load_metadata(root):
    source = json.loads((root / "source.json").read_text(encoding="utf-8"))
    for relative, expected in source["metadata_sha256"].items():
        if digest(contained(root, relative).read_bytes()) != expected:
            raise ValueError(f"Metadata hash mismatch: {relative}")
    label_map = json.loads((root / "label_map.json").read_text(encoding="utf-8"))
    if label_map != {letter: i for i, letter in enumerate(LETTERS)}:
        raise ValueError("Expected the shared A=0 through Z=25 label map")
    frames = {}
    all_paths, all_sources, all_images = set(), set(), set()
    for split, expected_count in COUNTS.items():
        rows = read_csv(root / "splits" / f"{split}.csv")
        if len(rows) != expected_count or Counter(r["label"] for r in rows) != {
            c: expected_count // 26 for c in LETTERS
        }:
            raise ValueError(f"Unexpected counts or class balance: {split}")
        if {r["participant"] for r in rows} != PEOPLE[split]:
            raise ValueError(f"Unexpected participants: {split}")
        for row in rows:
            label, person = row["label"], row["participant"]
            path = Path(row["path"])
            filename = row["source_filename"]
            if (row["split"] != split or int(row["class_id"]) != label_map[label]
                    or row["crop_policy"] != "padded_close_5pct_v1"
                    or path.parts != ("images", split, label, Path(filename).stem + ".png")
                    or Path(filename).name != filename
                    or not filename.startswith(f"{person}_{label}_")):
                raise ValueError(f"Inconsistent label, split or image path: {row['path']}")
            if person in {"P5", "P6"} and label in {"I", "V"}:
                raise ValueError("Ambiguous P5/P6 I/V records must remain excluded")
            for column, seen in (("path", all_paths), ("source_sha256", all_sources),
                                 ("image_sha256", all_images)):
                if row[column] in seen:
                    raise ValueError(f"Duplicate or cross-split overlap in {column}")
                seen.add(row[column])
        frames[split] = rows
    crops = {}
    for row in read_csv(root / "crops.csv"):
        if row["path"] in crops:
            raise ValueError(f"Duplicate crop coordinates: {row['path']}")
        box = tuple(int(row[k]) for k in ("left", "top", "right", "bottom"))
        left, top, right, bottom = box
        if not (0 <= left < right and 0 <= top < bottom):
            raise ValueError(f"Invalid crop rectangle: {row['path']}")
        crops[row["path"]] = box
    if set(crops) != all_paths:
        raise ValueError("Crop coordinates must match the fixed split membership exactly")
    return frames, crops


def render(raw, box):
    left, top, right, bottom = box
    if bottom > raw.shape[0] or right > raw.shape[1]:
        raise ValueError("Crop rectangle exceeds the raw image")
    crop = raw[top:bottom, left:right]
    height, width = crop.shape[:2]
    scale = 300 / max(height, width)
    resized_width, resized_height = round(width * scale), round(height * scale)
    resized = cv2.resize(
        crop, (resized_width, resized_height),
        interpolation=cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA,
    )
    x, y = (300 - resized_width) // 2, (300 - resized_height) // 2
    image = np.full((300, 300, 3), 255, dtype=np.uint8)
    image[y:y + resized_height, x:x + resized_width] = resized
    return image


def copy_metadata(source, destination):
    data = source.read_bytes()
    if destination.exists():
        if destination.read_bytes() != data:
            raise FileExistsError(f"Existing metadata differs: {destination}")
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(data)


def prepare(args):
    metadata = args.metadata.resolve()
    output = args.output.resolve()
    frames, crops = load_metadata(metadata)
    if not args.verify_only and args.source is None:
        raise ValueError("Pass --source pointing to the publisher's raw asl_dataset folder")
    source = args.source.resolve() if args.source is not None else None
    checked = 0
    for split in args.splits:
        for row in frames[split]:
            target = contained(output, row["path"])
            if args.verify_only:
                data = target.read_bytes()
            else:
                raw_path = contained(source, f"{row['label']}/{row['source_filename']}")
                raw_bytes = raw_path.read_bytes()
                if digest(raw_bytes) != row["source_sha256"]:
                    raise ValueError(f"Source hash mismatch: {raw_path}")
                raw = cv2.imdecode(np.frombuffer(raw_bytes, np.uint8), cv2.IMREAD_COLOR)
                if raw is None:
                    raise ValueError(f"Cannot decode image: {raw_path}")
                image = render(raw, crops[row["path"]])
                success, encoded = cv2.imencode(".png", image)
                if not success:
                    raise ValueError(f"Cannot encode crop: {row['path']}")
                data = encoded.tobytes()
            if digest(data) != row["image_sha256"]:
                raise ValueError(
                    f"Image hash mismatch: {row['path']}. Existing files are not replaced. "
                    "For a rebuild, use the recorded OpenCV/PNG encoder environment in source.json."
                )
            image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if image is None or image.shape != (300, 300, 3):
                raise ValueError(f"Expected a 300x300 colour image: {row['path']}")
            if not args.verify_only:
                if target.exists() and target.read_bytes() != data:
                    raise FileExistsError(f"Existing image differs: {target}")
                if not target.exists():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(data)
            checked += 1
        if not args.verify_only:
            copy_metadata(metadata / "splits" / f"{split}.csv",
                          output / "splits" / f"{split}.csv")
        print(f"Verified {split}: {len(frames[split])} images", flush=True)
    if not args.verify_only:
        for name in ("label_map.json", "crops.csv", "source.json"):
            copy_metadata(metadata / name, output / name)
    print(f"Verified {checked} images; no model training or inference performed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Publisher raw asl_dataset directory")
    parser.add_argument("--metadata", type=Path, default=METADATA_DIR)
    parser.add_argument("--output", type=Path, default=METADATA_DIR)
    parser.add_argument("--splits", nargs="+", choices=tuple(COUNTS), default=["train", "val"])
    parser.add_argument("--verify-only", action="store_true", help="Check existing crops without writing files")
    args = parser.parse_args()
    if len(set(args.splits)) != len(args.splits):
        parser.error("Specify each split only once")
    try:
        prepare(args)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"Dataset preparation failed: {exc}\n")


if __name__ == "__main__":
    main()
