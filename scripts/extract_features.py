"""Extract frozen XLS-R (wav2vec 2.0, 300M) layer-7 features from MDVR-KCL.

Pipeline (following Gimeno-Gomez et al., arXiv 2412.02006, Sec. IV-A / V-D):
  1. load wav -> mono float
  2. resample to 16 kHz
  3. EBU R128 loudness normalisation to -23 LUFS (pyloudnorm, ITU-R BS.1770)
  4. cut into 30 s windows with a 10 s hop (tail shorter than a full window is dropped)
  5. run frozen XLS-R 300M, keep the output of transformer layer 7 (1024-dim, 20 ms frames)
  6. save one float16 .npy per chunk + a metadata CSV

The input is any folder with the dataset layout <task>/<HC|PD>/*.wav: the processed dataset
(examiner removed, from diarize_dialogue.py) or an anonymised copy (from anonymize.py).

Usage:
  python extract_features.py --data_dir mdvr-kcl-dataset/processed --out_dir features [--device cuda:0]
  python extract_features.py --data_dir anon/knnvc --out_dir features_knnvc
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pyloudnorm as pyln
import soundfile as sf
import torch
import torchaudio

SR = 16_000
TARGET_LUFS = -23.0  # EBU R128 programme loudness target
LAYER = 7
WIN_S, HOP_S = 30, 10
TASKS = ["ReadText", "SpontaneousDialogue"]
# e.g. ID02_pd_2_0_0.wav ; one file is misnamed ID22hc_0_0_0.wav (missing underscore)
NAME_RE = re.compile(r"^ID(\d+)_?(hc|pd)_(\d+)_(\d+)_(\d+)$")


def load_audio(path: Path) -> np.ndarray:
    wav, sr = sf.read(str(path), dtype="float32", always_2d=True)
    wav = wav.mean(axis=1)  # mono
    wav = torchaudio.functional.resample(torch.from_numpy(wav), sr, SR).numpy()
    meter = pyln.Meter(SR)
    loudness = meter.integrated_loudness(wav)
    wav = pyln.normalize.loudness(wav, loudness, TARGET_LUFS)
    return wav.astype(np.float32), loudness


def chunk_starts(n_samples: int) -> list[int]:
    win, hop = WIN_S * SR, HOP_S * SR
    return list(range(0, n_samples - win + 1, hop))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True, type=Path)
    ap.add_argument("--out_dir", required=True, type=Path)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--tasks", nargs="+", default=TASKS, choices=TASKS)
    ap.add_argument("--batch", type=int, default=4)
    args = ap.parse_args()

    bundle = torchaudio.pipelines.WAV2VEC2_XLSR_300M
    assert bundle.sample_rate == SR
    model = bundle.get_model().to(args.device).eval()

    rows = []
    for task in args.tasks:
        for group in ["HC", "PD"]:
            for wav_path in sorted((args.data_dir / task / group).glob("*.wav")):
                m = NAME_RE.match(wav_path.stem)
                if m is None:
                    raise ValueError(f"unexpected filename {wav_path.name}")
                sid, hs, hy, u2, u3 = m.groups()
                assert hs.upper() == group, wav_path

                wav, lufs_in = load_audio(wav_path)
                starts = chunk_starts(len(wav))
                out_dir = args.out_dir / task
                out_dir.mkdir(parents=True, exist_ok=True)

                chunks = np.stack([wav[s : s + WIN_S * SR] for s in starts])
                feats = []
                with torch.inference_mode():
                    for i in range(0, len(chunks), args.batch):
                        x = torch.from_numpy(chunks[i : i + args.batch]).to(args.device)
                        layers, _ = model.extract_features(x, num_layers=LAYER)
                        feats.append(layers[LAYER - 1].half().cpu().numpy())
                feats = np.concatenate(feats)  # (n_chunks, T, 1024)

                for ci, (s, f) in enumerate(zip(starts, feats)):
                    fp = out_dir / f"ID{sid}_c{ci:02d}.npy"
                    np.save(fp, f)
                    rows.append(dict(
                        task=task, speaker=f"ID{sid}", label=int(hs == "pd"),
                        hy=int(hy), updrs_ii5=int(u2), updrs_iii18=int(u3),
                        source_file=wav_path.name, chunk=ci, start_s=s / SR,
                        n_frames=f.shape[0], path=str(fp.relative_to(args.out_dir)),
                        input_lufs=round(lufs_in, 2), duration_s=round(len(wav) / SR, 2),
                    ))
                print(f"{task}/{group}/{wav_path.name}: {len(wav)/SR:6.1f}s "
                      f"in={lufs_in:6.1f} LUFS -> {len(starts)} chunks, feat {feats.shape[1:]}",
                      flush=True)

    meta = pd.DataFrame(rows)
    meta.to_csv(args.out_dir / "metadata.csv", index=False)
    print(meta.groupby(["task", "label"]).agg(recordings=("speaker", "nunique"),
                                              chunks=("chunk", "size")))


if __name__ == "__main__":
    main()
