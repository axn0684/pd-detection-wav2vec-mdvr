"""Anonymise MDVR-KCL with kNN-VC (Baas et al., 2023), following Franzreb et al. (arXiv 2603.07544).

Modes
  knnvc   : WavLM-Large layer-6 features of the source are replaced, frame by frame, by the mean of
            their k=4 nearest neighbours (cosine) in the target speaker's matching set, then vocoded
            with the prematched HiFi-GAN.
  resynth : kNN-VCr in the paper. The source's own WavLM features go straight to the vocoder
            (no matching), which isolates the information lost by the WavLM + vocoder round trip.

Targets (knnvc only): LibriSpeech test-clean, 20 female and 20 male speakers with ~8 min each. These
speakers are unseen by the prematched vocoder (trained on train-clean-100). As in the paper, a target
of the same gender as the source is drawn at random for every recording; each target's matching set
is all of its test-clean audio, cached once. Source gender comes from metadata/speaker_gender.csv.

Input is the processed dataset (ReadText + examiner-free SpontaneousDialogue), preprocessed like the
PD features (16 kHz, EBU R128 -23 LUFS) before conversion. Outputs mirror the dataset layout, so
extract_features.py reads them directly:
  <out_dir>/<task>/<HC|PD>/<same name>.wav   16 kHz, 16-bit
  <out_dir>/conversion_log.csv               one row per recording: participant, group, gender, task,
                                             LibriSpeech target speaker/gender (knnvc), durations
The kNN-VC log of the reported run is tracked as results_knnvc/target_assignment.csv.

Usage:
  python anonymize.py --mode knnvc --data_dir mdvr-kcl-dataset/processed \
      --target_dir targets/librispeech/LibriSpeech --out_dir anon/knnvc
  python anonymize.py --mode resynth --data_dir mdvr-kcl-dataset/processed --out_dir anon/resynth
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyloudnorm as pyln
import soundfile as sf
import torch

from extract_features import NAME_RE, SR, TASKS, load_audio

TOPK = 4
SEG_S, CTX_S = 30, 2  # WavLM runs on 30 s pieces with 2 s of context each side (full attention on
                      # a 3-min recording does not fit in GPU memory); only the centre frames are kept
HOP = 320             # WavLM frame hop in samples (20 ms)


def wavlm_features(knnvc, wav: np.ndarray) -> torch.Tensor:
    """WavLM layer-6 features of a long waveform, computed piecewise with overlapping context."""
    seg, ctx = SEG_S * SR, CTX_S * SR
    if len(wav) <= seg + 2 * ctx:
        return knnvc.get_features(torch.from_numpy(wav))
    out = []
    for start in range(0, len(wav), seg):
        a, b = max(0, start - ctx), min(len(wav), start + seg + ctx)
        f = knnvc.get_features(torch.from_numpy(wav[a:b]))
        lo = (start - a) // HOP
        n = (min(start + seg, len(wav)) - start) // HOP
        out.append(f[lo:lo + n])
    return torch.cat(out)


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
                feats.append(wavlm_features(knnvc, wav).half().cpu())
        feats = torch.cat(feats)
        torch.save(feats, cache)
        print(f"matching set {cache.stem}: {len(feats)} frames ({len(feats) / 50 / 60:.1f} min)", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["knnvc", "resynth"])
    ap.add_argument("--data_dir", required=True, type=Path)
    ap.add_argument("--out_dir", required=True, type=Path)
    ap.add_argument("--target_dir", type=Path, help="LibriSpeech root holding SPEAKERS.TXT and test-clean/")
    ap.add_argument("--cache_dir", type=Path, default=Path("targets/librispeech_wavlm"))
    ap.add_argument("--gender_csv", type=Path, default=Path("metadata/speaker_gender.csv"))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.mode == "knnvc" and args.target_dir is None:
        ap.error("--target_dir is required for --mode knnvc")

    knnvc = load_knnvc(args.device)
    if args.mode == "knnvc":
        targets = target_matching_sets(knnvc, args.target_dir, args.cache_dir)
        loaded = {}
    gender = pd.read_csv(args.gender_csv).set_index("speaker").gender
    rng = np.random.default_rng(args.seed)

    rows, t0 = [], time.time()
    for task in TASKS:
        for src in sorted((args.data_dir / task).glob("*/*.wav")):
            sid = f"ID{NAME_RE.match(src.stem).group(1)}"
            g = gender[sid]
            wav, _ = load_audio(src)
            with torch.inference_mode():
                query = wavlm_features(knnvc, wav)
                if args.mode == "knnvc":
                    tgt = targets[g][rng.integers(len(targets[g]))]
                    if tgt not in loaded:
                        loaded[tgt] = torch.load(tgt).to(args.device).float()
                    out = knnvc.match(query, loaded[tgt], topk=TOPK)
                else:
                    tgt = None
                    out = knnvc.vocode(query[None]).cpu().squeeze()
            out = out.numpy().astype(np.float32)
            # same loudness target as the PD pipeline; leave headroom so the 16-bit file does not clip
            out = pyln.normalize.loudness(out, pyln.Meter(SR).integrated_loudness(out), -23.0)
            out = out / max(1.0, np.abs(out).max() / 0.99)
            dst = args.out_dir / task / src.parent.name / src.name
            dst.parent.mkdir(parents=True, exist_ok=True)
            sf.write(dst, out, SR, subtype="PCM_16")
            tgt_gender, _, tgt_spk = tgt.stem.partition("_") if tgt is not None else ("", "", "")
            rows.append(dict(speaker=sid, group=src.parent.name, speaker_gender=g, task=task, source_file=src.name,
                             librispeech_speaker=tgt_spk, librispeech_gender=tgt_gender,
                             duration_in_s=round(len(wav) / SR, 2), duration_out_s=round(len(out) / SR, 2)))
            print(f"{task}/{src.name} -> {tgt.stem if tgt is not None else 'resynth'} ({time.time() - t0:.0f}s)",
                  flush=True)

    log = pd.DataFrame(rows)
    log.to_csv(args.out_dir / "conversion_log.csv", index=False)
    print(f"done: {len(log)} recordings in {time.time() - t0:.0f}s")
    if args.mode == "knnvc":
        print(log.groupby("speaker_gender").librispeech_speaker.agg(["nunique", "size"]))


if __name__ == "__main__":
    main()
