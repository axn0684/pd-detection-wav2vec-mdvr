"""Remove the examiner from the MDVR-KCL SpontaneousDialogue recordings.

Each dialogue holds the participant and the examiner. The examiner is the same person in every
recording, which is what identifies them:

  1. Silero VAD finds speech regions (16 kHz).
  2. Speech is cut into 1.5 s windows (0.5 s hop) and embedded with SpeechBrain ECAPA-TDNN
     (spkrec-ecapa-voxceleb). Regions shorter than a window get one window of their own length.
  3. Per recording, windows are clustered into 2 speakers (agglomerative, cosine, average linkage).
  4. The examiner cluster is the one whose centroid recurs across recordings: each centroid is
     scored by its similarity to the other recordings' centroids, the better one per recording is
     taken as the examiner, and an examiner prototype is averaged from those (refined twice).
  5. Every window is scored by its cosine similarity to the examiner prototype. Across all
     recordings these scores are bimodal (participant ~0, examiner ~0.5, valley ~0.25), so one
     threshold (EXAMINER_COS) separates them. Each 10 ms speech frame averages the scores of the
     windows covering it, is thresholded, and the labels are median-smoothed over 0.5 s.
  6. An examiner turn runs from the start of examiner speech to its end, as long as no participant
     speech comes in between. Each turn is replaced by 1 s of silence; everything else is kept.

Outputs (<out_dir> is a complete copy of the dataset layout, so extract_features.py reads it directly)
  <out_dir>/SpontaneousDialogue/<HC|PD>/<same name>.wav  16 kHz, 16-bit, examiner removed
  <out_dir>/ReadText -> the original ReadText folder (symlink; no examiner in read speech)
  <out_dir>/segments.csv     one row per labelled speech segment (file, start_s, end_s, speaker)
  <out_dir>/recordings.csv   per recording: durations, speech per speaker, turns removed, similarities

Usage:
  python diarize_dialogue.py --data_dir mdvr-kcl-dataset/26-29_09_2017_KCL \
      --out_dir mdvr-kcl-dataset/processed [--device cuda:0]
"""
import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio
from scipy.ndimage import median_filter
from sklearn.cluster import AgglomerativeClustering

SR = 16_000
FRAME = 160  # 10 ms
WIN_S, HOP_S, MIN_WIN_S = 1.5, 0.5, 0.4
SMOOTH_FRAMES = 51  # ~0.5 s median filter
GAP_S = 1.0  # silence that replaces each examiner turn
EXAMINER_COS = 0.25  # valley of the bimodal window-to-prototype similarity histogram
TASK = "SpontaneousDialogue"


def load_16k(path: Path) -> torch.Tensor:
    wav, sr = sf.read(str(path), dtype="float32", always_2d=True)
    return torchaudio.functional.resample(torch.from_numpy(wav.mean(axis=1)), sr, SR)


def windows(regions: list[dict]) -> list[tuple[int, int]]:
    """(start, end) sample windows over the VAD speech regions."""
    win, hop, out = int(WIN_S * SR), int(HOP_S * SR), []
    for r in regions:
        s, e = r["start"], r["end"]
        if e - s < MIN_WIN_S * SR:
            continue
        if e - s <= win:
            out.append((s, e))
            continue
        starts = list(range(s, e - win + 1, hop))
        if starts[-1] + win < e:
            starts.append(e - win)
        out += [(t, t + win) for t in starts]
    return out


@torch.inference_mode()
def embed(enc, wav: torch.Tensor, wins: list[tuple[int, int]], device: str) -> torch.Tensor:
    embs = []
    for s, e in wins:  # windows differ in length only for short regions; batching is not worth it
        embs.append(enc.encode_batch(wav[s:e][None].to(device)).squeeze())
    return F.normalize(torch.stack(embs).float().cpu(), dim=-1)


def find_examiner(recs: dict) -> torch.Tensor:
    """Pick, per recording, the cluster whose centroid recurs across recordings; return the prototype."""
    names = list(recs)
    cents = {n: torch.stack([F.normalize(recs[n]["emb"][recs[n]["cl"] == k].mean(0), dim=0) for k in (0, 1)])
             for n in names}
    score = {}
    for n in names:  # mean over other recordings of the best match among their two centroids
        others = torch.cat([cents[m] for m in names if m != n])  # (2*(R-1), D)
        sim = cents[n] @ others.T  # (2, 2*(R-1))
        score[n] = sim.view(2, -1, 2).max(-1).values.mean(-1)
    pick = {n: int(score[n].argmax()) for n in names}
    for _ in range(2):
        proto = F.normalize(torch.stack([cents[n][pick[n]] for n in names]).mean(0), dim=0)
        pick = {n: int((cents[n] @ proto).argmax()) for n in names}
    proto = F.normalize(torch.stack([cents[n][pick[n]] for n in names]).mean(0), dim=0)
    for n in names:
        recs[n]["exam_k"] = pick[n]
        recs[n]["cents"] = cents[n]
    return proto


def frame_labels(rec: dict, proto: torch.Tensor) -> np.ndarray:
    """Per 10 ms frame: 1 examiner, 0 participant, -1 non-speech."""
    n_frames = len(rec["wav"]) // FRAME
    margin = (rec["emb"] @ proto).numpy() - EXAMINER_COS  # >0: examiner
    acc, cnt = np.zeros(n_frames), np.zeros(n_frames)
    for (s, e), m in zip(rec["wins"], margin):
        acc[s // FRAME:e // FRAME] += m
        cnt[s // FRAME:e // FRAME] += 1
    speech = np.zeros(n_frames, bool)
    for r in rec["regions"]:
        speech[r["start"] // FRAME:r["end"] // FRAME] = True
    # speech frames not covered by any window (regions < MIN_WIN_S) take the nearest covered frame
    covered = np.flatnonzero(cnt > 0)
    score = np.where(cnt > 0, acc / np.maximum(cnt, 1), np.nan)
    if len(covered):
        idx = np.searchsorted(covered, np.arange(n_frames)).clip(0, len(covered) - 1)
        left = covered[(idx - 1).clip(0)]
        right = covered[idx]
        nearest = np.where(np.abs(np.arange(n_frames) - left) < np.abs(right - np.arange(n_frames)), left, right)
        score = np.where(np.isnan(score), score[nearest], score)
    lab = (median_filter(np.nan_to_num(score), SMOOTH_FRAMES) > 0).astype(int)
    lab[~speech] = -1
    return lab


def segments(lab: np.ndarray) -> list[tuple[int, int, int]]:
    """Runs of equal label as (start_frame, end_frame, label)."""
    edges = np.flatnonzero(np.diff(lab)) + 1
    bounds = np.r_[0, edges, len(lab)]
    return [(int(a), int(b), int(lab[a])) for a, b in zip(bounds[:-1], bounds[1:])]


def examiner_turns(segs: list[tuple[int, int, int]]) -> list[tuple[int, int]]:
    """Merge examiner segments separated only by non-speech into turns (frame ranges)."""
    turns, cur = [], None
    for a, b, l in segs:
        if l == 1:
            cur = (cur[0], b) if cur else (a, b)
        elif l == 0 and cur:
            turns.append(cur)
            cur = None
    if cur:
        turns.append(cur)
    return turns


def embed_all(args, enc, vad, get_speech_timestamps) -> dict:
    recs = {}
    for path in sorted((args.data_dir / TASK).glob("*/*.wav")):
        wav = load_16k(path)
        regions = get_speech_timestamps(wav, vad, sampling_rate=SR, min_speech_duration_ms=250,
                                        min_silence_duration_ms=200, speech_pad_ms=30)
        wins = windows(regions)
        emb = embed(enc, wav, wins, args.device)
        cl = AgglomerativeClustering(n_clusters=2, metric="cosine", linkage="average").fit_predict(emb.numpy())
        recs[path.name] = dict(path=path, group=path.parent.name, wav=wav, regions=regions, wins=wins,
                               emb=emb, cl=torch.from_numpy(cl))
        print(f"{path.name}: {len(wav) / SR:.0f}s, {len(regions)} speech regions, {len(wins)} windows", flush=True)

    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True, type=Path)
    ap.add_argument("--out_dir", required=True, type=Path)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    from speechbrain.inference.speaker import EncoderClassifier
    enc = EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb",
                                         savedir=str(Path.home() / ".cache/speechbrain/spkrec-ecapa-voxceleb"),
                                         run_opts={"device": args.device})
    vad, (get_speech_timestamps, *_) = torch.hub.load("snakers4/silero-vad", "silero_vad", trust_repo=True)

    cache = args.out_dir / "embeddings.pt"
    if cache.exists():
        recs = torch.load(cache, weights_only=False)
        print(f"loaded cached VAD + embeddings for {len(recs)} recordings")
    else:
        recs = embed_all(args, enc, vad, get_speech_timestamps)
        args.out_dir.mkdir(parents=True, exist_ok=True)
        torch.save(recs, cache)

    proto = find_examiner(recs)

    seg_rows, rec_rows = [], []
    for name, r in recs.items():
        lab = frame_labels(r, proto)
        segs = segments(lab)
        turns = examiner_turns(segs)
        wav = r["wav"].numpy()
        keep, last = [], 0
        for a, b in turns:
            keep += [wav[last:a * FRAME], np.zeros(int(GAP_S * SR), np.float32)]
            last = b * FRAME
        keep.append(wav[last:])
        out = np.concatenate(keep)
        out_path = args.out_dir / TASK / r["group"] / name
        out_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(out_path, np.clip(out, -1, 1), SR, subtype="PCM_16")

        seg_rows += [dict(file=name, start_s=a / 100, end_s=b / 100, speaker="examiner" if l == 1 else "participant")
                     for a, b, l in segs if l >= 0]
        cos = (r["emb"] @ proto).numpy()
        rec_rows.append(dict(
            file=name, group=r["group"], duration_in_s=round(len(wav) / SR, 1), duration_out_s=round(len(out) / SR, 1),
            speech_participant_s=round((lab == 0).sum() / 100, 1), speech_examiner_s=round((lab == 1).sum() / 100, 1),
            examiner_turns=len(turns),
            examiner_window_share=round(float((cos > EXAMINER_COS).mean()), 3),
            median_cos_examiner_windows=round(float(np.median(cos[cos > EXAMINER_COS])), 3) if (cos > EXAMINER_COS).any() else None,
        ))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    read = args.out_dir / "ReadText"
    if not read.exists():
        read.symlink_to(os.path.relpath((args.data_dir / "ReadText").resolve(), args.out_dir.resolve()))
    pd.DataFrame(seg_rows).to_csv(args.out_dir / "segments.csv", index=False)
    rr = pd.DataFrame(rec_rows)
    rr.to_csv(args.out_dir / "recordings.csv", index=False)
    pd.set_option("display.width", 200)
    print(rr.to_string(index=False))
    print(rr[["duration_in_s", "duration_out_s", "speech_participant_s", "speech_examiner_s"]].describe().round(1))


if __name__ == "__main__":
    main()
