"""Extract frozen XLS-R (wav2vec 2.0, 300M) layer-7 features from MDVR-KCL segments.

Input: a data folder with metadata.csv (audio_path, speech_type, label, speaker_id, split) and the
segment wavs under <data_dir>/processed/<audio_path>. Segments are the diarized recordings cut into
pieces of up to 15 s; each segment is one sample, with no further chunking.

Pipeline (following Gimeno-Gomez et al., arXiv 2412.02006):
  1. load wav -> mono float, resample to 16 kHz
  2. EBU R128 loudness normalisation to -23 LUFS (pyloudnorm)
  3. run frozen XLS-R 300M, keep transformer layer 7 (1024-dim, 20 ms frames)
  4. save one float16 .npy per segment + a metadata CSV

Usage:
  python extract_features.py --data_dir data --out_dir features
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
TASKS = {"read": "ReadText", "spontaneous": "SpontaneousDialogue"}
SEGMENT_RE = re.compile(r"^(ID\d+)_?(hc|pd)_.*_chunk(\d+)$")  # e.g. ID00_hc_0_0_0_chunk3


def load_audio(path: Path) -> tuple[np.ndarray, float]:
    wav, sr = sf.read(str(path), dtype="float32", always_2d=True)
    wav = torchaudio.functional.resample(torch.from_numpy(wav.mean(axis=1)), sr, SR).numpy()
    loudness = pyln.Meter(SR).integrated_loudness(wav)
    wav = pyln.normalize.loudness(wav, loudness, TARGET_LUFS)
    return wav.astype(np.float32), loudness


def read_metadata(data_dir: Path) -> pd.DataFrame:
    """metadata.csv with task, speaker, numeric label and segment index added."""
    meta = pd.read_csv(data_dir / "metadata.csv")
    meta["task"] = meta.speech_type.map(TASKS)
    meta["speaker"] = meta.speaker_id
    meta["label"] = (meta.label == "pd").astype(int)
    meta["chunk"] = [int(SEGMENT_RE.match(Path(p).stem).group(3)) for p in meta.audio_path]
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True, type=Path)
    ap.add_argument("--out_dir", required=True, type=Path)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    model = torchaudio.pipelines.WAV2VEC2_XLSR_300M.get_model().to(args.device).eval()
    meta = read_metadata(args.data_dir)
    rows = []
    for r in meta.itertuples():
        wav, lufs_in = load_audio(args.data_dir / "processed" / r.audio_path)
        with torch.inference_mode():
            layers, _ = model.extract_features(torch.from_numpy(wav)[None].to(args.device), num_layers=LAYER)
        feat = layers[LAYER - 1][0].half().cpu().numpy()  # (T, 1024)
        out = args.out_dir / Path(r.audio_path).with_suffix(".npy")
        out.parent.mkdir(parents=True, exist_ok=True)
        np.save(out, feat)
        rows.append(dict(task=r.task, speaker=r.speaker, label=r.label, chunk=r.chunk, split=r.split,
                         audio_path=r.audio_path, duration_s=round(len(wav) / SR, 2),
                         input_lufs=round(lufs_in, 2), n_frames=feat.shape[0],
                         path=str(out.relative_to(args.out_dir))))
    out_meta = pd.DataFrame(rows)
    out_meta.to_csv(args.out_dir / "metadata.csv", index=False)
    print(out_meta.groupby(["task", "split", "label"]).agg(speakers=("speaker", "nunique"),
                                                          segments=("path", "size")))


if __name__ == "__main__":
    main()
