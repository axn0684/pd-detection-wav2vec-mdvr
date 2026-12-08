"""Anonymise MDVR-KCL segments with kNN-VC (Baas et al., 2023), following Franzreb et al. (arXiv 2603.07544).

Each WavLM-Large layer-6 frame is replaced by the mean of its k=4 nearest frames (cosine) in the
target speaker's audio, then vocoded with the prematched HiFi-GAN.

Targets: the target speaker of each participant is fixed in metadata/vc_metadata.csv (target_id, a
LibriSpeech/LibriTTS speaker ID). The matching set is all of that speaker's LibriSpeech utterances,
from whichever subset holds them.

The output folder mirrors the input (metadata.csv + processed/<audio_path>, 16 kHz), so
extract_features.py reads it directly. conversion_log.csv records the target of each recording.

Usage:
  python anonymize.py --data_dir data --librispeech_dir targets/librispeech/LibriSpeech --out_dir anon/knnvc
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

from extract_features import SR, TARGET_LUFS, load_audio, read_metadata

TOPK = 4
FRAMES_PER_MIN = 50 * 60  # WavLM: 20 ms frames


def load_knnvc(device):
    return torch.hub.load("bshall/knn-vc", "knn_vc", prematched=True, trust_repo=True, pretrained=True,
                          device=device)


def matching_set(knnvc, librispeech_dir: Path, spk: str, cache_dir: Path) -> Path:
    """WavLM features of all of a speaker's LibriSpeech utterances, cached as <cache_dir>/<spk>.pt."""
    cache = cache_dir / f"{spk}.pt"
    if not cache.exists():
        files = sorted(librispeech_dir.glob(f"*/{spk}/*/*.flac"))
        assert files, f"no LibriSpeech audio for speaker {spk} under {librispeech_dir}"
        feats = []
        for f in files:
            wav, _ = load_audio(f)
            with torch.inference_mode():
                feats.append(knnvc.get_features(torch.from_numpy(wav)).half().cpu())
        feats = torch.cat(feats)
        cache.parent.mkdir(parents=True, exist_ok=True)
        torch.save(feats, cache)
        print(f"matching set {spk}: {len(files)} utterances, {len(feats) / FRAMES_PER_MIN:.1f} min", flush=True)
    return cache


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True, type=Path)
    ap.add_argument("--out_dir", required=True, type=Path)
    ap.add_argument("--librispeech_dir", required=True, type=Path, help="LibriSpeech root holding the subsets")
    ap.add_argument("--targets", type=Path, default=Path("metadata/vc_metadata.csv"))
    ap.add_argument("--cache_dir", type=Path, default=Path("targets/librispeech_wavlm"))
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    knnvc = load_knnvc(args.device)
    target_of = pd.read_csv(args.targets).groupby("speaker_id").target_id.agg(lambda t: str(t.unique().item()))
    meta = read_metadata(args.data_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(args.data_dir / "metadata.csv", args.out_dir / "metadata.csv")

    rows, t0 = [], time.time()
    for (task, sid), segs in meta.groupby(["task", "speaker"], sort=True):
        tgt = target_of[sid]
        match_feats = torch.load(matching_set(knnvc, args.librispeech_dir, tgt, args.cache_dir))
        match_feats = match_feats.to(args.device).float()
        for path in segs.audio_path:
            wav, _ = load_audio(args.data_dir / "processed" / path)
            with torch.inference_mode():
                out = knnvc.match(knnvc.get_features(torch.from_numpy(wav)), match_feats, topk=TOPK)
            out = out.numpy().astype(np.float32)
            # same loudness as the PD features; leave headroom so the 16-bit file does not clip
            out = pyln.normalize.loudness(out, pyln.Meter(SR).integrated_loudness(out), TARGET_LUFS)
            out = out / max(1.0, np.abs(out).max() / 0.99)
            dst = args.out_dir / "processed" / path
            dst.parent.mkdir(parents=True, exist_ok=True)
            sf.write(dst, out, SR, subtype="PCM_16")
        rows.append(dict(speaker=sid, group="PD" if segs.label.iloc[0] else "HC", task=task,
                         split=segs.split.iloc[0], segments=len(segs), target_speaker=tgt,
                         matching_set_min=round(len(match_feats) / FRAMES_PER_MIN, 1)))
        print(f"{task}/{sid}: {len(segs)} segments -> {tgt} ({time.time() - t0:.0f}s)", flush=True)

    log = pd.DataFrame(rows)
    log.to_csv(args.out_dir / "conversion_log.csv", index=False)
    print(f"done: {len(log)} recordings, {log.segments.sum()} segments in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
