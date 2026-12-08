"""Import externally converted segments (one folder per VC model) into the layout extract_features.py reads.

Input files are named <speech_type>_<label>_<segment stem>.wav, e.g. read_hc_ID00_hc_0_0_0_chunk0.wav.
Each is copied to <out_dir>/processed/<audio_path> of the matching segment in <data_dir>/metadata.csv,
and metadata.csv is copied alongside. Every segment must be present.

Usage:
  python import_vc.py --data_dir data --vc_dir vc_outputs/outputs/uuvc --out_dir anon/uuvc
"""
import argparse
import shutil
from pathlib import Path

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True, type=Path)
    ap.add_argument("--vc_dir", required=True, type=Path)
    ap.add_argument("--out_dir", required=True, type=Path)
    args = ap.parse_args()

    meta = pd.read_csv(args.data_dir / "metadata.csv")
    src = {f"{r.speech_type}_{r.label}_{Path(r.audio_path).name}": r.audio_path for r in meta.itertuples()}
    found = {f.name for f in args.vc_dir.glob("*.wav")}
    missing, extra = set(src) - found, found - set(src)
    assert not missing and not extra, f"{args.vc_dir}: {len(missing)} missing, {len(extra)} unmatched files"

    for name, audio_path in src.items():
        dst = args.out_dir / "processed" / audio_path
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(args.vc_dir / name, dst)
    shutil.copy(args.data_dir / "metadata.csv", args.out_dir / "metadata.csv")
    print(f"{args.vc_dir.name}: {len(src)} segments -> {args.out_dir}")


if __name__ == "__main__":
    main()
