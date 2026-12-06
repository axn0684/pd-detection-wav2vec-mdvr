"""Train and evaluate PD vs HC classifiers on XLS-R layer-7 chunk features (MDVR-KCL).

Classifiers
  attn_head : the `self_ssl` baseline of Gimeno-Gomez et al. (arXiv 2412.02006):
              single-head self-attention (D=1024) -> mean over time -> LayerNorm -> Swish -> Linear(2),
              AdamW lr 4e-4, cosine decay over 5 epochs, batch 8, cross-entropy.
  logreg    : sanity baseline, time-averaged features -> standardise -> logistic regression (C=0.01).

Both use features standardised with the median / std of healthy-control frames in the training
fold (paper Eq. 3) and per-chunk loss weights that give every speaker and both classes equal weight.

Evaluation
  * speaker-level StratifiedGroupKFold(5), repeated for 10 seeds (each seed reshuffles the folds)
  * one prediction per recording = mean of its chunk P(PD), threshold 0.5
  * per seed, metrics over all out-of-fold recording predictions; reported as mean +- sd over seeds

Test sets and augmentation
  * --test name=feature_dir ...: every trained model scores the held-out speakers' chunks in each
    test set (matched by speaker and chunk index), normalised with the training fold's HC
    statistics. Without --test, the test set is --feat_dir itself.
  * --augment feature_dir: VC data augmentation. The training speakers' chunks from this feature
    set (e.g. their kNN-VC conversions) are added to every training fold, so each training speaker
    appears once in their own voice and once in a target voice. Held-out speakers are never added.
    The HC statistics and speaker weights are computed over the combined training set.

Usage:
  python train_eval.py --feat_dir features --out_dir results --test original=features knnvc=features_knnvc
  python train_eval.py --feat_dir features --augment features_knnvc --out_dir results_augmented \
      --test original=features knnvc=features_knnvc
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, recall_score,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

TASKS = ["ReadText", "SpontaneousDialogue"]
MODELS = ["attn_head", "logreg"]
N_FOLDS, N_SEEDS = 5, 10
EPOCHS, BATCH, LR = 5, 8, 4e-4


# ----------------------------------------------------------------------------- model
class SelfSSLHead(nn.Module):
    def __init__(self, d=1024):
        super().__init__()
        self.attn = nn.MultiheadAttention(d, num_heads=1, batch_first=True)
        self.cls = nn.Sequential(nn.LayerNorm(d), nn.SiLU(), nn.Linear(d, 2))

    def forward(self, x):  # x: (B, T, D); all chunks are 30 s, so T is constant and no mask is needed
        h, _ = self.attn(x, x, x, need_weights=False)
        return self.cls(h.mean(dim=1))


def train_attn_head(X, y, w, seed, device):
    torch.manual_seed(seed)
    model = SelfSSLHead(X.shape[-1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS * int(np.ceil(len(X) / BATCH)))
    gen = torch.Generator().manual_seed(seed)
    model.train()
    for _ in range(EPOCHS):
        for idx in torch.randperm(len(X), generator=gen).split(BATCH):
            idx = idx.to(device)
            loss = F.cross_entropy(model(X[idx].float()), y[idx], reduction="none")
            loss = (loss * w[idx]).sum() / w[idx].sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    return model


@torch.inference_mode()
def predict_attn_head(model, X):
    model.eval()
    return torch.cat([model(X[i:i + 32].float()).softmax(-1)[:, 1]
                      for i in range(0, len(X), 32)]).cpu().numpy()


def fit_logreg(X_tr, y_tr, w_tr):
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=5000))
    clf.fit(X_tr.float().mean(1).cpu().numpy(), y_tr, logisticregression__sample_weight=w_tr)
    return clf


def predict_logreg(clf, X_te):
    return clf.predict_proba(X_te.float().mean(1).cpu().numpy())[:, 1]


# ----------------------------------------------------------------------------- helpers
def hc_normaliser(X_tr, y_tr):
    """Per-dimension median / std over all frames of healthy-control training chunks (paper Eq. 3)."""
    hc = X_tr[y_tr == 0].reshape(-1, X_tr.shape[-1]).float()
    return hc.median(dim=0).values, hc.std(dim=0).clamp_min(1e-6)


def sample_weights(meta_tr):
    """1 / (chunks of that speaker), then rescaled so both classes carry equal total weight."""
    w = 1.0 / meta_tr.groupby("speaker")["chunk"].transform("size").to_numpy()
    y = meta_tr["label"].to_numpy()
    for c in (0, 1):
        w[y == c] /= w[y == c].sum()
    return w / w.mean()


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
    )


# ----------------------------------------------------------------------------- experiment
def load_chunks(meta, feat_dir, device):
    return torch.from_numpy(np.stack([np.load(feat_dir / p) for p in meta.path])).to(device)  # fp16


def aligned_chunks(meta, task, feat_dir, device):
    """Load the chunks of another feature set in the order of `meta` (same speaker and chunk index)."""
    other = pd.read_csv(feat_dir / "metadata.csv")
    other = meta[["speaker", "chunk"]].merge(other[other.task == task], on=["speaker", "chunk"], how="left")
    assert other.path.notna().all(), f"{feat_dir}: chunks missing for {task}"
    return load_chunks(other, feat_dir, device)


def run_task(task, meta, feat_dir, test_dirs, device, augment_dir=None):
    meta = meta[meta.task == task].reset_index(drop=True)
    print(f"\n=== {task}: {meta.speaker.nunique()} speakers, {len(meta)} chunks", flush=True)
    X_all = load_chunks(meta, feat_dir, device)
    y_all = torch.tensor(meta.label.to_numpy(), device=device)
    tests = {name: aligned_chunks(meta, task, d, device) for name, d in test_dirs.items()}
    X_aug = aligned_chunks(meta, task, augment_dir, device) if augment_dir else None
    rec = meta.groupby("speaker", as_index=False).agg(label=("label", "first"))

    rows = []
    for seed in range(N_SEEDS):
        t0 = time.time()
        folds = StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=seed)
        for fold, (tr_r, te_r) in enumerate(folds.split(rec, rec.label, groups=rec.speaker)):
            tr = meta.speaker.isin(rec.speaker[tr_r]).to_numpy()
            te = meta.speaker.isin(rec.speaker[te_r]).to_numpy()
            assert not set(meta.speaker[tr]) & set(meta.speaker[te])
            tr_t, te_t = torch.from_numpy(tr).to(device), torch.from_numpy(te).to(device)

            X_raw, y_tr, meta_tr = X_all[tr_t], y_all[tr_t], meta[tr]
            if X_aug is not None:  # training speakers again, in their converted voice
                X_raw = torch.cat([X_raw, X_aug[tr_t]])
                y_tr = torch.cat([y_tr, y_tr])
                meta_tr = pd.concat([meta_tr, meta_tr], ignore_index=True)
            med, std = hc_normaliser(X_raw, y_tr)
            X_tr = ((X_raw.float() - med) / std).half()
            del X_raw
            w_tr = sample_weights(meta_tr.reset_index(drop=True))

            model = train_attn_head(X_tr, y_tr, torch.tensor(w_tr, device=device, dtype=torch.float32),
                                    seed * 100 + fold, device)
            clf = fit_logreg(X_tr, meta_tr.label.to_numpy(), w_tr)
            for test_name, X_test in tests.items():
                X_te = ((X_test[te_t].float() - med) / std).half()
                preds = {"attn_head": predict_attn_head(model, X_te), "logreg": predict_logreg(clf, X_te)}
                for name, p in preds.items():
                    d = meta.loc[te, ["speaker", "label", "chunk"]].assign(
                        p_pd=p, model=name, seed=seed, fold=fold, test_set=test_name)
                    rows.append(d)
            del model, X_tr
        print(f"  seed {seed} done ({time.time() - t0:.0f}s)", flush=True)

    chunks = pd.concat(rows, ignore_index=True)
    recs = (chunks.groupby(["test_set", "model", "seed", "fold", "speaker"], as_index=False)
            .agg(label=("label", "first"), p_pd=("p_pd", "mean"), n_chunks=("chunk", "size")))
    return chunks, recs


def summarise(recs):
    out = {}
    for name in MODELS:
        r = recs[recs.model == name]
        per_seed = pd.DataFrame([metrics(g.label.to_numpy(), g.p_pd.to_numpy()) for _, g in r.groupby("seed")])
        cms = np.stack([confusion_matrix(g.label, (g.p_pd >= 0.5).astype(int), labels=[0, 1])
                        for _, g in r.groupby("seed")])
        per_fold_f1 = [f1_score(g.label, (g.p_pd >= 0.5).astype(int), average="macro")
                       for _, g in r.groupby(["seed", "fold"])]
        out[name] = {
            "metrics": {k: {"mean": per_seed[k].mean(), "sd": per_seed[k].std()} for k in per_seed},
            "confusion_matrix_mean": {"rows=true [HC, PD], cols=pred [HC, PD]": cms.mean(0).round(1).tolist()},
            "f1_macro_per_fold": {"mean": float(np.mean(per_fold_f1)), "sd": float(np.std(per_fold_f1, ddof=1))},
        }
    return out


def results_table(summary):
    lines = ["| Task | Test set | Model | Macro-F1 | PD F1 | Sensitivity | Specificity | AUC | EER |",
             "|---|---|---|---|---|---|---|---|---|"]
    for task, by_test in summary.items():
        for test, res in by_test.items():
            for name, s in res.items():
                m = s["metrics"]
                cells = [f"{100 * m[k]['mean']:.1f} ± {100 * m[k]['sd']:.1f}"
                         for k in ["f1_macro", "f1_pd", "sensitivity", "specificity", "auc", "eer"]]
                lines.append(f"| {task} | {test} | {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat_dir", required=True, type=Path)
    ap.add_argument("--out_dir", required=True, type=Path)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--tasks", nargs="+", default=TASKS, choices=TASKS)
    ap.add_argument("--augment", type=Path, default=None,
                    help="feature_dir whose training-speaker chunks are added to every training fold")
    ap.add_argument("--test", nargs="+", default=None,
                    help="name=feature_dir test sets (default: the training features, named 'original')")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    meta = pd.read_csv(args.feat_dir / "metadata.csv")
    tests = {"original": args.feat_dir} if args.test is None else \
        {n: Path(p) for n, _, p in (t.partition("=") for t in args.test)}

    summary = {}
    for task in args.tasks:
        chunks, recs = run_task(task, meta, args.feat_dir, tests, args.device, args.augment)
        chunks.to_csv(args.out_dir / f"{task}_chunk_predictions.csv", index=False)
        recs.to_csv(args.out_dir / f"{task}_recording_predictions.csv", index=False)
        summary[task] = {t: summarise(g) for t, g in recs.groupby("test_set", sort=False)}

    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    table = results_table(summary)
    (args.out_dir / "results.md").write_text(
        f"Trained on `{args.feat_dir}`" + (f" + `{args.augment}` (augmentation)" if args.augment else "")
        + ". Per-recording metrics (%), mean ± SD over 10 seeds of speaker-level 5-fold CV.\n\n" + table + "\n")
    print("\n" + table)
    for task, by_test in summary.items():
        for test, res in by_test.items():
            for name, s in res.items():
                print(f"{task:20s} {test:10s} {name:10s} confusion (true HC/PD x pred HC/PD): "
                      f"{s['confusion_matrix_mean']}  per-fold macro-F1: "
                      f"{100 * s['f1_macro_per_fold']['mean']:.1f} ± {100 * s['f1_macro_per_fold']['sd']:.1f}")


if __name__ == "__main__":
    main()
