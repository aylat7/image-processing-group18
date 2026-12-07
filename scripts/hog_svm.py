"""HOG/SVM training and evaluation, using the group's shared image/split interfaces.

Run from the repository root: python scripts/hog_svm.py --help
The historical baseline is kept separately from new validation-only experiments.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import platform
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
import sklearn
import skimage
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC, SVC
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common
from scripts.hog_contract import hog_features

NAMES = ("train", "val", "test")


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_splits():
    frames = {name: common.load_split(name) for name in NAMES}
    for name, frame in frames.items():
        if frame.empty or frame.path.duplicated().any():
            raise ValueError(f"{name}: empty split or duplicate paths")
        if set(frame.label) != set(common.CLASSES) or frame.y.isna().any():
            raise ValueError(f"{name}: expected all 26 letter labels")
        for raw, absolute in zip(frame.path, frame.abs_path):
            rel = Path(str(raw).replace("\\", "/"))
            if rel.is_absolute() or ".." in rel.parts or "webcam_test" in [p.lower() for p in rel.parts]:
                raise ValueError(f"Invalid training split path: {raw}")
            if not Path(absolute).resolve().is_relative_to(common.DATA_DIR.resolve()):
                raise ValueError(f"Path leaves data directory: {raw}")
    for a, b in itertools.combinations(NAMES, 2):
        if set(frames[a].path) & set(frames[b].path):
            raise ValueError(f"Paths overlap: {a}/{b}")
    return frames


def audit_duplicates(frames, workers=4):
    """Byte hashes are an identity check, never a fitted feature transform."""
    hashes = {}
    for name, frame in frames.items():
        missing = [p for p in frame.abs_path if not Path(p).is_file()]
        if missing:
            raise FileNotFoundError(f"{name}: {len(missing)} images missing; first: {missing[0]}")
        with ThreadPoolExecutor(max_workers=workers) as pool:
            hashes[name] = list(pool.map(sha256, frame.abs_path))
    records = []
    for a, b in itertools.combinations(NAMES, 2):
        for digest in sorted(set(hashes[a]) & set(hashes[b])):
            records.append(dict(split_a=a, split_b=b, sha256=digest,
                                paths_a=frames[a].loc[np.array(hashes[a]) == digest, "path"].tolist(),
                                paths_b=frames[b].loc[np.array(hashes[b]) == digest, "path"].tolist()))
    # Validation/test overlap cannot be fixed by dropping training rows.
    if set(hashes["val"]) & set(hashes["test"]):
        raise ValueError("Exact validation/test duplicates: resolve the shared split before tuning")
    holdout = set(hashes["val"]) | set(hashes["test"])
    keep = np.array([h not in holdout for h in hashes["train"]])
    removed = frames["train"].loc[~keep, "path"].tolist()
    result = {name: frame.copy() for name, frame in frames.items()}
    result["train"] = frames["train"].loc[keep].reset_index(drop=True)
    if set(result["train"].label) != set(common.CLASSES):
        raise ValueError("Duplicate removal removed a complete training class")
    # Cache fingerprints include ordered paths, content hashes and HOG implementation.
    fingerprints = {}
    for name, frame in result.items():
        lookup = dict(zip(frames[name].path, hashes[name]))
        fingerprints[name] = hashlib.sha256(json.dumps(
            [(p, lookup[p]) for p in frame.path]).encode()).hexdigest()
    return result, dict(cross_split_duplicates=records, removed_train_paths=removed,
                        policy="remove train copies of validation/test images; shared CSVs unchanged",
                        source_counts={k: len(v) for k, v in frames.items()},
                        effective_counts={k: len(v) for k, v in result.items()}), fingerprints


def extract(frame, params, cache_dir, fingerprint, workers=4):
    spec = dict(params=params, fingerprint=fingerprint, skimage=skimage.__version__,
                opencv=cv2.__version__, size=common.HOG_IMG_SIZE, preprocessing="BGR-gray-INTER_AREA-/255")
    key = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
    cache = Path(cache_dir) / f"{key}.npy"
    if cache.exists():
        x = np.load(cache, allow_pickle=False)
    else:
        def one(path):
            return hog_features(common.load_image(path), params=params)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            x = np.stack(list(pool.map(one, frame.abs_path)))
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache, x, allow_pickle=False)
    if x.ndim != 2 or len(x) != len(frame) or not np.isfinite(x).all():
        raise ValueError(f"Invalid feature cache: {cache}")
    return x


def scores(y, prediction, *, labels=None):
    return dict(acc=float(accuracy_score(y, prediction)),
                macro_f1=float(f1_score(y, prediction, labels=common.CLASSES if labels is None else labels,
                                       average="macro", zero_division=0)), n=int(len(y)))


def fit_candidate(x, y, params):
    if params["kernel"] == "linear":
        svm = LinearSVC(C=params["C"], class_weight=params["class_weight"],
                        dual=False, tol=1e-4, max_iter=50000, random_state=common.SEED)
    else:
        svm = SVC(C=params["C"], kernel="rbf", gamma="scale", cache_size=512,
                  class_weight=params["class_weight"], random_state=common.SEED,
                  decision_function_shape="ovr", break_ties=True)
    # Match the group's baseline: HOG block normalization, no extra feature scaling.
    model = Pipeline([("svm", svm)])
    with warnings.catch_warnings(record=True) as caught, threadpool_limits(limits=1):
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(x, y)
    if any(issubclass(w.category, ConvergenceWarning) for w in caught):
        raise RuntimeError(f"Candidate did not converge: {params}")
    return model


def trial_key(params, svm, stage):
    return json.dumps(dict(stage=stage, hog_params=params, **svm), sort_keys=True)


def fit_trial_record(x_train, y_train, x_val, y_val, params, svm, stage, checkpoint):
    """One independent fit; joblib workers share read-only memory-mapped features."""
    checkpoint = Path(checkpoint)
    row_path = checkpoint.with_suffix(".json")
    if checkpoint.is_file() and row_path.is_file():
        return json.loads(row_path.read_text())
    t0 = time.perf_counter()
    reused_fit = checkpoint.is_file()
    fitted = joblib.load(checkpoint) if reused_fit else fit_candidate(x_train, y_train, svm)
    val = scores(y_val, fitted.predict(x_val))
    record = dict(stage=stage, hog_params=params, **svm, **val,
                  fit_and_val_seconds=None if reused_fit else time.perf_counter() - t0)
    if reused_fit:
        record["reused_fit"] = True
        record["validation_seconds"] = time.perf_counter() - t0
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(fitted, checkpoint)
    save_json(row_path, record)
    return record


def evaluate(model, params, frame, out, *, metadata=False):
    """Evaluate a frozen model; no fitting or model selection occurs here."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    x = np.stack([hog_features(common.load_image(p), params=params)
                  for p in frame.abs_path])
    prediction = model.predict(x)
    margins = model.decision_function(x)
    order = np.argsort(-margins, axis=1)
    cols = np.asarray([str(c) if isinstance(c, str) else common.CLASSES[int(c)]
                       for c in model.classes_])
    gap = np.sort(margins, axis=1)[:, -1] - np.sort(margins, axis=1)[:, -2]
    result = frame[["path", "label"]].rename(columns={"label": "true"}).copy()
    result["pred"] = prediction
    result["margin_gap"] = gap
    result["top3"] = [" ".join(cols[row[:3]]) for row in order]
    if metadata:
        for column in ("participant", "lighting", "background", "session"):
            if column in frame.columns:
                result[column] = frame[column].to_numpy()
    result.to_csv(out / "predictions_test.csv", index=False)
    cm = confusion_matrix(frame.label, prediction, labels=common.CLASSES)
    pd.DataFrame(cm, index=common.CLASSES, columns=common.CLASSES).to_csv(out / "confusion_matrix_counts.csv")
    report = classification_report(frame.label, prediction, labels=common.CLASSES,
                                   output_dict=True, zero_division=0)
    pd.DataFrame(report).T.to_csv(out / "classification_report.csv")
    summary = scores(frame.label, prediction)
    summary["class_support"] = {c: int((frame.label == c).sum()) for c in common.CLASSES}
    static = ~frame.label.isin(["J", "Z"])
    summary["static24"] = scores(frame.loc[static, "label"], prediction[static],
                                  labels=[c for c in common.CLASSES if c not in ("J", "Z")]) if static.any() else None
    summary["jz_analysis"] = {}
    for letter, partner in (("J", "I"), ("Z", "D")):
        i, j = common.CLASS_TO_IDX[letter], common.CLASS_TO_IDX[partner]
        total = int(cm[i].sum())
        summary["jz_analysis"][letter] = dict(n=total, recall=float(cm[i, i] / total) if total else None,
                                              expected_partner=partner, to_partner=int(cm[i, j]))
    summary["top_confusions"] = sorted(
        [dict(true=a, pred=b, count=int(cm[i, j])) for i, a in enumerate(common.CLASSES)
         for j, b in enumerate(common.CLASSES) if i != j and cm[i, j]],
        key=lambda r: (-r["count"], r["true"], r["pred"]))[:10]
    if metadata:
        summary["by_condition"] = {}
        for key, group in result.groupby(["lighting", "background"]):
            summary["by_condition"][" / ".join(key)] = scores(group.true, group.pred)
        summary["by_participant"] = {str(k): scores(g.true, g.pred)
                                      for k, g in result.groupby("participant")}
    save_json(out / "metrics.json", summary)
    plot_results(frame, prediction, gap, cm, out)
    return summary


def plot_results(frame, prediction, gap, cm, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    normalized = cm / cm.sum(1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(10, 9))
    im = ax.imshow(normalized, cmap="Blues", vmin=0, vmax=1)
    ax.set(xticks=range(26), xticklabels=common.CLASSES, yticks=range(26),
           yticklabels=common.CLASSES, xlabel="Predicted", ylabel="True",
           title="HOG + SVM: frozen-model evaluation (row fractions)")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(out / "confusion_matrix_test.png", dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(2, 6, figsize=(14, 5))
    records = []
    for row, correct in enumerate((True, False)):
        candidates = np.flatnonzero((prediction == frame.label.to_numpy()) == correct)
        seen, selected = set(), []
        for i in sorted(candidates, key=lambda k: -gap[k]):
            pair = (frame.label.iloc[i], prediction[i])
            if pair not in seen:
                seen.add(pair)
                selected.append(i)
            if len(selected) == 6:
                break
        for ax in axes[row]:
            ax.axis("off")
        for ax, i in zip(axes[row], selected):
            ax.imshow(cv2.cvtColor(common.load_image(frame.abs_path.iloc[i]), cv2.COLOR_BGR2RGB))
            ax.set_title(f"true {frame.label.iloc[i]} / pred {prediction[i]}\ngap {gap[i]:.2f}", fontsize=9)
            records.append(dict(path=frame.path.iloc[i], true=frame.label.iloc[i],
                                pred=prediction[i], margin_gap=float(gap[i]), correct=correct))
    fig.suptitle("Correct (top), errors (bottom); largest margin gaps, distinct label pairs. Scores are not probabilities.")
    fig.tight_layout(rect=(0, 0, 1, .90), h_pad=3)
    fig.savefig(out / "examples_correct_vs_errors.png", dpi=150)
    plt.close(fig)
    pd.DataFrame(records).to_csv(out / "selected_examples.csv", index=False)


def train(args):
    out = Path(args.output).resolve()
    if out.exists() and any(out.iterdir()) and not args.resume:
        raise ValueError(f"Output already contains files; choose a new directory: {out}")
    if (out / "metrics.json").exists():
        raise ValueError("This experiment already completed; choose a new output directory")
    common.set_seed()
    frames, audit, fingerprints = audit_duplicates(read_splits(), args.workers)
    out.mkdir(parents=True, exist_ok=True)
    save_json(out / "duplicate_audit.json", audit)
    configs = [dict(orientations=o, pixels_per_cell=(p, p), cells_per_block=(b, b), block_norm="L2-Hys")
               for o, p, b in itertools.product((9, 12), (8, 16), (2, 3))]
    c_grid = [0.01, 0.1, 1.0]
    protocol = dict(seed=common.SEED, selection="validation macro-F1; first declared candidate wins exact ties",
                    search="staged: HOG geometry at linear C=.1; then C/kernel/class_weight at winning geometry",
                    hog_grid=configs, C_grid=c_grid, kernels=["linear", "rbf"],
                    class_weights=[None, "balanced"], rbf_gamma="scale", scaler="none (shared HOG block normalization only)",
                    rbf_decision_rule="ovr argmax, break_ties=True, matching app score ranking",
                    final_fit="train only, no train+val refit", audit=audit,
                    split_sha256={s: sha256(common.SPLITS_DIR / f"{s}.csv") for s in NAMES},
                    fingerprint=fingerprints, preprocessing="common.preprocess_hog, white padding retained",
                    env=dict(python=platform.python_version(), sklearn=sklearn.__version__,
                             skimage=skimage.__version__, numpy=np.__version__, joblib=joblib.__version__))
    # This declaration is persisted BEFORE fitting and BEFORE evaluating test predictions.
    if args.resume:
        previous = json.loads((out / "protocol.json").read_text())
        if previous != json.loads(json.dumps(protocol)):
            raise ValueError("Cannot resume: data, settings, or software environment changed")
    else:
        save_json(out / "protocol.json", protocol)
    print("Effective counts:", audit["effective_counts"], "removed:", audit["removed_train_paths"], flush=True)
    ledger = out / "validation_search.json"
    trials = json.loads(ledger.read_text()) if args.resume and ledger.exists() else []
    existing = {trial_key(r["hog_params"], {k: r[k] for k in ("C", "kernel", "class_weight")}, r["stage"]): r
                for r in trials}
    checkpoint_root = Path(args.cache) / "candidates" / hashlib.sha256(
        json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    best_hog = None
    def matrices(params):
        return {s: extract(frames[s], params, args.cache, fingerprints[s], args.workers) for s in ("train", "val")}
    def checkpoint(params, svm, stage):
        return checkpoint_root / (hashlib.sha256(trial_key(params, svm, stage).encode()).hexdigest() + ".joblib")
    def accept(record):
        trials.append(record)
        save_json(ledger, trials)
        print(json.dumps(record), flush=True)
        return record
    def trial(params, svm, stage, x):
        key = trial_key(params, svm, stage)
        if key in existing:
            print("Resumed completed candidate:", key, flush=True)
            return existing[key]
        return accept(fit_trial_record(x["train"], frames["train"].label.to_numpy(),
                                       x["val"], frames["val"].label.to_numpy(), params, svm,
                                       stage, checkpoint(params, svm, stage)))
    for params in configs:
        record = trial(params, dict(C=.1, kernel="linear", class_weight=None), "hog", matrices(params))
        if best_hog is None or record["macro_f1"] > best_hog[1]["macro_f1"]:
            best_hog = (params, record)
    params, record = best_hog
    x = matrices(params)
    settings = [dict(C=c, kernel=k, class_weight=w)
                for c, k, w in itertools.product(c_grid, ("linear", "rbf"), (None, "balanced"))]
    pending = [s for s in settings if trial_key(params, s, "svm") not in existing]
    records = joblib.Parallel(n_jobs=args.jobs, return_as="generator", max_nbytes="1M",
                             temp_folder=str(Path(args.cache) / "parallel"))(
        joblib.delayed(fit_trial_record)(x["train"], frames["train"].label.to_numpy(),
                                        x["val"], frames["val"].label.to_numpy(), params, s,
                                        "svm", checkpoint(params, s, "svm")) for s in pending)
    for result in records:
        accept(result)
        existing[trial_key(params, {k: result[k] for k in ("C", "kernel", "class_weight")}, "svm")] = result
    winner = best_hog[1]
    for setting in settings:
        record = existing[trial_key(params, setting, "svm")]
        if record["macro_f1"] > winner["macro_f1"]:
            winner = record
    chosen_svm = {k: winner[k] for k in ("C", "kernel", "class_weight")}
    chosen_checkpoint = checkpoint(params, chosen_svm, winner["stage"])
    # Older metric-only checkpoints can resume selection; only the winner needs refitting.
    model = joblib.load(chosen_checkpoint) if chosen_checkpoint.is_file() else fit_candidate(
        x["train"], frames["train"].label.to_numpy(), chosen_svm)
    artifact = dict(model=model, classes=common.CLASSES, hog_params=params, calibrated=False,
                    selected_hparams={k: winner[k] for k in ("C", "kernel", "class_weight")}, protocol=protocol)
    joblib.dump(artifact, out / "model.joblib")
    pd.DataFrame(trials).to_csv(out / "validation_search.csv", index=False)
    # The test feature matrix is first constructed here, after the winner is frozen.
    test = evaluate(model, params, frames["test"], out / "test")
    heldout_duplicates = {p for r in audit["cross_split_duplicates"]
                          if r["split_a"] == "train" and r["split_b"] == "test" for p in r["paths_b"]}
    clean = frames["test"].loc[~frames["test"].path.isin(heldout_duplicates)].reset_index(drop=True)
    clean_summary = evaluate(model, params, clean, out / "test_without_original_duplicates") if heldout_duplicates else test
    # Round-trip through the same loader used by the app, with stored HOG settings.
    from scripts.hog_contract import HogSvm
    loaded = HogSvm(out / "model.joblib")
    probe = frames["test"].iloc[:8]
    expected = model.predict(np.stack([hog_features(common.load_image(p), params=params) for p in probe.abs_path]))
    actual = [loaded.predict(common.load_image(p)).letter for p in probe.abs_path]
    if actual != list(expected):
        raise AssertionError("App-loader round-trip predictions differ")
    summary = dict(model="HOG + SVM (validation-tuned)", selected=winner, test=test,
                   clean_test=clean_summary, duplicate_audit=audit, app_loader_roundtrip=True,
                   artifact_sha256=sha256(out / "model.joblib"), protocol=protocol)
    save_json(out / "metrics.json", summary)
    print("FINISHED", json.dumps({"selected": winner, "test": test, "app_loader_roundtrip": True}), flush=True)


def webcam(args):
    # Metadata rows are evaluated as saved crops; do not crop/flip them a second time.
    meta = common.WEBCAM_TEST_DIR / "metadata.csv"
    if not meta.is_file():
        raise FileNotFoundError(f"Webcam evaluation needs {meta}; ask Sushant for held-out recordings")
    frame = pd.read_csv(meta, keep_default_na=False)
    required = {"path", "label", "participant", "lighting", "background", "session"}
    if not required.issubset(frame.columns) or frame.empty or frame.path.duplicated().any():
        raise ValueError("Invalid/empty webcam metadata or duplicate paths")
    if not set(frame.label).issubset(common.CLASSES):
        raise ValueError("Webcam metadata has an unknown label")
    if not set(frame.lighting).issubset({"normal", "dim"}) or not set(frame.background).issubset({"plain", "cluttered"}):
        raise ValueError("Unknown lighting/background condition")
    frame["abs_path"] = [str(common.DATA_DIR / p) for p in frame.path]
    root = common.WEBCAM_TEST_DIR.resolve()
    for path in frame.abs_path:
        if not Path(path).resolve().is_relative_to(root) or not Path(path).is_file():
            raise ValueError(f"Missing webcam_test image or path outside webcam_test: {path}")
    from scripts.hog_contract import HogSvm
    loaded = HogSvm(args.model)
    summary = evaluate(loaded.model, loaded.hog_params, frame, args.output, metadata=True)
    print(json.dumps(summary, indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)
    tune = sub.add_parser("train", help="validation-only staged tuning; duplicate-safe effective training set")
    tune.add_argument("--output", default="results/hog_svm_tuned")
    tune.add_argument("--cache", default=".hog_cache")
    tune.add_argument("--workers", type=int, default=4)
    tune.add_argument("--jobs", type=int, default=2, help="independent SVM fits in parallel; use 1 on low-memory machines")
    tune.add_argument("--resume", action="store_true", help="resume incomplete runs only when the protocol matches exactly")
    tune.set_defaults(func=train)
    web = sub.add_parser("webcam", help="evaluate a frozen model on held-out webcam trials")
    web.add_argument("--model", type=Path, default=common.MODELS_DIR / "hog_svm.joblib")
    web.add_argument("--output", default="results/hog_svm_webcam")
    web.set_defaults(func=webcam)
    args = ap.parse_args()
    if getattr(args, "workers", 1) < 1 or getattr(args, "jobs", 1) < 1:
        ap.error("--workers and --jobs must be positive")
    args.func(args)


if __name__ == "__main__":
    main()
