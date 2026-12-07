"""Anonymise MDVR-KCL segments with kNN-VC (Baas et al., 2023), following Franzreb et al. (arXiv 2603.07544).

WavLM-Large layer-6 features of the source are replaced, frame by frame, by the mean of their k=4
nearest neighbours (cosine) in the target speaker's matching set, then vocoded with the prematched
HiFi-GAN. The converted speech is used as training augmentation and as a test set (train_eval.py).

Targets: LibriSpeech test-clean, 20 female and 20 male speakers with ~8 min each, unseen by the
prematched vocoder (trained on train-clean-100). Each recording (participant x task) gets one random
target of the participant's gender, shared by all of its segments. Each target's matching set is
all of its test-clean audio, cached once. Participant gender comes from metadata/speaker_gender.csv.

Input is the segment data folder (metadata.csv + processed/<audio_path>). Segments are preprocessed
like the PD features (16 kHz, EBU R128 -23 LUFS) before conversion. The output folder has the same
layout, so extract_features.py reads it directly:
  <out_dir>/metadata.csv                  copy of the input metadata
  <out_dir>/processed/<audio_path>        16 kHz, 16-bit
  <out_dir>/conversion_log.csv            one row per recording: participant, group, gender, task,
                                          split, LibriSpeech target speaker/gender, segments
The log of the reported run is tracked as metadata/knnvc_targets.csv.

Usage:
  python anonymize.py --data_dir data --target_dir targets/librispeech/LibriSpeech --out_dir anon/knnvc
"""
import argparse
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyloudnorm as pyln
import soundfile as sf
import torch

from extract_features import SR, load_audio, read_metadata

TOPK = 4


def load_knnvc(device):
    return torch.hub.load("bshall/knn-vc", "knn_vc", prematched=True, trust_repo=True, pretrained=True,
                          device=device)


def librispeech_genders(root: Path, subset: str = "test-clean") -> dict[str, str]:
    out = {}
    for line in open(root / "SPEAKERS.TXT"):
        if line.startswith(";"):
            continue
        parts = [p.strip() for p in line.split("|")]
        if len(parts) >= 3 and parts[2] == subset:
            out[parts[0]] = {"F": "female", "M": "male"}[parts[1]]
    return out


def target_matching_sets(knnvc, root: Path, cache_dir: Path) -> dict[str, list[Path]]:
    """Cache one WavLM matching set per test-clean speaker; return {gender: [cache files]}."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    genders = librispeech_genders(root)
    out = {"female": [], "male": []}
    for spk_dir in sorted((root / "test-clean").iterdir()):
        spk = spk_dir.name
        cache = cache_dir / f"{genders[spk]}_{spk}.pt"
        out[genders[spk]].append(cache)
        if cache.exists():
            continue
        feats = []
        for f in sorted(spk_dir.glob("*/*.flac")):
            wav, _ = load_audio(f)
            with torch.inference_mode():
                feats.append(knnvc.get_features(torch.from_numpy(wav)).half().cpu())
        feats = torch.cat(feats)
        torch.save(feats, cache)
        print(f"matching set {cache.stem}: {len(feats)} frames ({len(feats) / 50 / 60:.1f} min)", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True, type=Path)
    ap.add_argument("--out_dir", required=True, type=Path)
    ap.add_argument("--target_dir", required=True, type=Path,
                    help="LibriSpeech root holding SPEAKERS.TXT and test-clean/")
    ap.add_argument("--cache_dir", type=Path, default=Path("targets/librispeech_wavlm"))
    ap.add_argument("--gender_csv", type=Path, default=Path("metadata/speaker_gender.csv"))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    knnvc = load_knnvc(args.device)
    targets = target_matching_sets(knnvc, args.target_dir, args.cache_dir)
    loaded = {}
    gender = pd.read_csv(args.gender_csv).set_index("speaker").gender
    rng = np.random.default_rng(args.seed)
    meta = read_metadata(args.data_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(args.data_dir / "metadata.csv", args.out_dir / "metadata.csv")

    rows, t0 = [], time.time()
    for (task, sid), segs in meta.groupby(["task", "speaker"], sort=True):
        g = gender[sid]
        tgt = targets[g][rng.integers(len(targets[g]))]  # one target per recording
        if tgt not in loaded:
            loaded[tgt] = torch.load(tgt).to(args.device).float()
        for path in segs.audio_path:
            wav, _ = load_audio(args.data_dir / "processed" / path)
            with torch.inference_mode():
                out = knnvc.match(knnvc.get_features(torch.from_numpy(wav)), loaded[tgt], topk=TOPK)
            out = out.numpy().astype(np.float32)
            # same loudness target as the PD pipeline; leave headroom so the 16-bit file does not clip
            out = pyln.normalize.loudness(out, pyln.Meter(SR).integrated_loudness(out), -23.0)
            out = out / max(1.0, np.abs(out).max() / 0.99)
            dst = args.out_dir / "processed" / path
            dst.parent.mkdir(parents=True, exist_ok=True)
            sf.write(dst, out, SR, subtype="PCM_16")
        tgt_gender, _, tgt_spk = tgt.stem.partition("_")
        rows.append(dict(speaker=sid, group="PD" if segs.label.iloc[0] else "HC", speaker_gender=g, task=task,
                         split=segs.split.iloc[0], segments=len(segs),
                         librispeech_speaker=tgt_spk, librispeech_gender=tgt_gender))
        print(f"{task}/{sid}: {len(segs)} segments -> {tgt.stem} ({time.time() - t0:.0f}s)", flush=True)

    log = pd.DataFrame(rows)
    log.to_csv(args.out_dir / "conversion_log.csv", index=False)
    print(f"done: {len(log)} recordings, {log.segments.sum()} segments in {time.time() - t0:.0f}s")
    print(log.groupby("speaker_gender").librispeech_speaker.agg(["nunique", "size"]))


if __name__ == "__main__":
    main()
