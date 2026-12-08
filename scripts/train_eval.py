"""Train and evaluate the PD vs HC classifier on XLS-R layer-7 segment features (MDVR-KCL).

Evaluation
  * default: the fixed speaker-level split in metadata.csv (stratified by label, 70/30): 25 training
    speakers and 12 val speakers. Val is the test set; nothing is tuned on it. Single run.
  * --cv: 5-fold speaker-level cross-validation over all 37 speakers (StratifiedGroupKFold by label),
    repeated for 10 seeds that reshuffle the folds. Per seed, metrics are computed over all
    out-of-fold predictions and reported as mean +- SD across seeds.

Classifier
  Each segment (up to 15 s) is averaged over time into one 1024-dim vector, standardised on the
  training set, and classified with L2 logistic regression (C=0.01, not tuned). Loss weights give
  every speaker and both classes equal total weight. One prediction per recording = mean of its
  segments' P(PD), threshold 0.5. --tasks Mixed pools both tasks into one model; it is still
  scored per recording (speaker x task).

Test sets and augmentation
  * --test name=feature_dir ...: the trained model scores the test speakers' segments in each test
    set (matched by speaker and segment). Without --test, the test set is --feat_dir itself.
  * --augment feature_dir: VC data augmentation. The training speakers' segments from this feature
    set (e.g. their kNN-VC conversions) are added to the training set, so each training speaker
    appears once in their own voice and once in a target voice. Test speakers are never added.
  * To train on converted speech only, pass the VC feature set as --feat_dir.

Usage:
  T="original=features knnvc=features_knnvc uuvc=features_uuvc"
  python train_eval.py --feat_dir features --out_dir results/fixed_original --test $T
  python train_eval.py --cv --feat_dir features --augment features_knnvc --out_dir results/cv_aug_knnvc --test $T
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, recall_score,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

TASKS = ["ReadText", "SpontaneousDialogue"]
MIXED = "Mixed"  # both tasks pooled: one model, scored per recording
C = 0.01
N_FOLDS, N_SEEDS = 5, 10
KEY = ["task", "speaker", "chunk"]
REPORTED = ["accuracy", "f1_macro", "f1_pd", "sensitivity", "specificity", "auc", "eer"]


# ----------------------------------------------------------------------------- data
def segment_means(meta, feat_dir):
    """Time-averaged features, one 1024-dim vector per segment (float64 for a stable fit)."""
    return np.stack([np.load(feat_dir / p).astype(np.float32).mean(0) for p in meta.path]).astype(np.float64)


def aligned_means(meta, feat_dir):
    """Segment means of another feature set in the order of `meta` (same task, speaker and segment)."""
    other = meta[KEY].merge(pd.read_csv(feat_dir / "metadata.csv"), on=KEY, how="left")
    assert other.path.notna().all(), f"{feat_dir}: segments missing"
    return segment_means(other, feat_dir)


def sample_weights(meta_tr):
    """1 / (segments of that speaker), then rescaled so both classes carry equal total weight."""
    w = 1.0 / meta_tr.groupby("speaker")["chunk"].transform("size").to_numpy()
    y = meta_tr["label"].to_numpy()
    for c in (0, 1):
        w[y == c] /= w[y == c].sum()
    return w / w.mean()


# ----------------------------------------------------------------------------- metrics
def eer(y, p):
    """Equal error rate: where false-positive rate == false-negative rate (linear interpolation)."""
    fpr, tpr, _ = roc_curve(y, p)
    d = (1 - tpr) - fpr
    i = int(np.argmax(d <= 0))
    if i == 0 or d[i] == 0:
        return fpr[i]
    a = d[i - 1] / (d[i - 1] - d[i])
    return fpr[i - 1] + a * (fpr[i] - fpr[i - 1])


def metrics(y, p):
    yhat = (p >= 0.5).astype(int)
    return dict(
        f1_macro=f1_score(y, yhat, average="macro"),
        f1_pd=f1_score(y, yhat, pos_label=1),
        accuracy=accuracy_score(y, yhat),
        sensitivity=recall_score(y, yhat, pos_label=1),
        specificity=recall_score(y, yhat, pos_label=0),
        auc=roc_auc_score(y, p),
        eer=eer(y, p),
        confusion_matrix=confusion_matrix(y, yhat, labels=[0, 1]).tolist(),  # rows true [HC, PD]
    )


def summarise(df):
    """Metrics per seed, then mean (and SD across seeds when there is more than one)."""
    per_seed = [metrics(g.label.to_numpy(), g.p_pd.to_numpy()) for _, g in df.groupby("seed")]
    out = {k: float(np.mean([m[k] for m in per_seed])) for k in REPORTED}
    if len(per_seed) > 1:
        out["sd"] = {k: float(np.std([m[k] for m in per_seed], ddof=1)) for k in REPORTED}
    out["confusion_matrix"] = np.mean([m["confusion_matrix"] for m in per_seed], axis=0).round(1).tolist()
    return out


# ----------------------------------------------------------------------------- experiment
def splits(meta, cv):
    """Yield (seed, fold, train mask, test mask) over speakers."""
    if not cv:
        yield 0, 0, (meta.split == "train").to_numpy(), (meta.split == "val").to_numpy()
        return
    spk = meta.groupby("speaker", as_index=False).agg(label=("label", "first"))
    for seed in range(N_SEEDS):
        folds = StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=seed)
        for fold, (tr_s, te_s) in enumerate(folds.split(spk, spk.label, groups=spk.speaker)):
            yield (seed, fold, meta.speaker.isin(spk.speaker[tr_s]).to_numpy(),
                   meta.speaker.isin(spk.speaker[te_s]).to_numpy())


def run_task(task, meta, feat_dir, test_dirs, augment_dir=None, cv=False):
    meta = (meta if task == MIXED else meta[meta.task == task]).reset_index(drop=True)
    print(f"=== {task}: {meta.speaker.nunique()} speakers, {len(meta)} segments", flush=True)
    X = segment_means(meta, feat_dir)
    y = meta.label.to_numpy()
    X_aug = aligned_means(meta, augment_dir) if augment_dir else None
    tests = {name: aligned_means(meta, d) for name, d in test_dirs.items()}

    rows = []
    for seed, fold, tr, te in splits(meta, cv):
        assert not set(meta.speaker[tr]) & set(meta.speaker[te])
        X_tr, y_tr, meta_tr = X[tr], y[tr], meta[tr]
        if X_aug is not None:  # training speakers again, in their converted voice
            X_tr = np.concatenate([X_tr, X_aug[tr]])
            y_tr = np.concatenate([y_tr, y_tr])
            meta_tr = pd.concat([meta_tr, meta_tr], ignore_index=True)
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000))
        clf.fit(X_tr, y_tr, logisticregression__sample_weight=sample_weights(meta_tr.reset_index(drop=True)))
        for name, X_test in tests.items():
            rows.append(meta.loc[te, ["task", "speaker", "label", "chunk", "audio_path"]].assign(
                p_pd=clf.predict_proba(X_test[te])[:, 1], test_set=name, seed=seed, fold=fold))
    segs = pd.concat(rows, ignore_index=True)
    recs = (segs.groupby(["test_set", "seed", "fold", "task", "speaker"], as_index=False, sort=False)
            .agg(label=("label", "first"), p_pd=("p_pd", "mean"), n_segments=("chunk", "size")))
    return segs, recs


def results_table(summary, level):
    lines = ["| Task | Test set | Accuracy | Macro-F1 | PD F1 | Sensitivity | Specificity | AUC | EER |",
             "|---|---|---|---|---|---|---|---|---|"]
    for task, by_test in summary.items():
        for test, s in by_test.items():
            m = s[level]
            cells = [f"{100 * m[k]:.1f}" + (f" ± {100 * m['sd'][k]:.1f}" if "sd" in m else "") for k in REPORTED]
            lines.append(f"| {task} | {test} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat_dir", required=True, type=Path)
    ap.add_argument("--out_dir", required=True, type=Path)
    ap.add_argument("--tasks", nargs="+", default=TASKS, choices=TASKS + [MIXED])
    ap.add_argument("--cv", action="store_true", help="5-fold speaker CV x 10 seeds instead of the fixed split")
    ap.add_argument("--augment", type=Path, default=None,
                    help="feature_dir whose training-speaker segments are added to the training set")
    ap.add_argument("--test", nargs="+", default=None,
                    help="name=feature_dir test sets (default: the training features, named 'original')")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    meta = pd.read_csv(args.feat_dir / "metadata.csv")
    tests = {"original": args.feat_dir} if args.test is None else \
        {n: Path(p) for n, _, p in (t.partition("=") for t in args.test)}

    summary = {}
    for task in args.tasks:
        segs, recs = run_task(task, meta, args.feat_dir, tests, args.augment, args.cv)
        segs.to_csv(args.out_dir / f"{task}_segment_predictions.csv", index=False)
        recs.to_csv(args.out_dir / f"{task}_recording_predictions.csv", index=False)
        summary[task] = {t: {"recording": summarise(recs[recs.test_set == t]),
                             "segment": summarise(segs[segs.test_set == t])} for t in tests}

    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    trained = f"`{args.feat_dir}`" + (f" + `{args.augment}` (augmentation)" if args.augment else "")
    protocol = (f"{N_FOLDS}-fold speaker cross-validation over all speakers, mean ± SD over {N_SEEDS} seeds"
                if args.cv else "fixed split, tested on the val speakers")
    text = (f"Trained on {trained}; {protocol}. Logistic regression, metrics in %.\n\n"
            f"Per recording:\n\n{results_table(summary, 'recording')}\n\n"
            f"Per segment:\n\n{results_table(summary, 'segment')}\n")
    (args.out_dir / "results.md").write_text(text)
    print("\n" + text)
    for task, by_test in summary.items():
        for test, s in by_test.items():
            print(f"{task:20s} {test:10s} confusion (rows true HC/PD) recording {s['recording']['confusion_matrix']}"
                  f"  segment {s['segment']['confusion_matrix']}")


if __name__ == "__main__":
    main()
