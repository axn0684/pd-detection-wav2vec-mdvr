# Parkinson's disease detection from original and anonymised speech (MDVR-KCL)

PD vs healthy-control (HC) detection on [MDVR-KCL](https://zenodo.org/records/2867216) phone recordings, before and after speaker anonymisation by voice conversion (VC), following [Franzreb et al.](https://arxiv.org/abs/2603.07544). The detector is logistic regression on frozen XLS-R layer-7 features ([Gimeno-Gómez et al.](https://arxiv.org/abs/2412.02006)). Each model is tested on original speech and on five VC systems: kNN-VC (run here) and CosyVoice, R-VC, UUVC and Vevo2 (converted by a team member). Six models are compared:
- **Original:** trained on original speech.
- **+ VC:** trained on original speech plus one VC system's copies of the training speakers (VC as data augmentation).

## Results

Macro-F1 (%) per recording, 5-fold speaker cross-validation over all 37 speakers, mean ± SD over 10 seeds. Rows are the training set, columns the test speech; **bold** marks a model tested on the VC system it was trained with.

| Task | Trained on | Original | kNN-VC | CosyVoice | R-VC | UUVC | Vevo2 |
|---|---|---|---|---|---|---|---|
| ReadText | Original | 83.9 ± 3.7 | 60.2 ± 3.7 | 68.3 ± 4.2 | 41.3 ± 6.2 | 53.3 ± 5.7 | 46.3 ± 3.4 |
|  | + kNN-VC | 76.0 ± 5.9 | **83.4 ± 6.1** | 76.9 ± 4.0 | 60.2 ± 5.8 | 42.8 ± 5.1 | 71.5 ± 4.1 |
|  | + CosyVoice | 80.9 ± 4.8 | 81.6 ± 4.1 | **87.1 ± 4.0** | 58.3 ± 5.8 | 46.2 ± 5.4 | 65.6 ± 3.9 |
|  | + R-VC | 81.3 ± 5.4 | 75.1 ± 3.5 | 76.5 ± 4.4 | **73.8 ± 5.2** | 41.4 ± 5.0 | 71.6 ± 1.9 |
|  | + UUVC | 78.1 ± 3.1 | 78.6 ± 6.1 | 76.3 ± 4.3 | 51.3 ± 3.4 | **68.1 ± 4.0** | 57.9 ± 3.6 |
|  | + Vevo2 | 82.4 ± 4.0 | 71.3 ± 4.8 | 69.8 ± 6.7 | 57.3 ± 5.6 | 42.9 ± 5.8 | **77.4 ± 5.1** |
| SpontaneousDialogue | Original | 81.8 ± 4.8 | 59.5 ± 4.5 | 65.7 ± 3.3 | 43.1 ± 4.2 | 56.8 ± 4.4 | 61.2 ± 5.4 |
|  | + kNN-VC | 78.2 ± 4.7 | **76.2 ± 4.4** | 72.2 ± 4.0 | 55.1 ± 4.3 | 48.7 ± 5.7 | 57.2 ± 4.6 |
|  | + CosyVoice | 80.6 ± 3.9 | 70.6 ± 2.4 | **70.5 ± 3.0** | 48.5 ± 5.4 | 57.5 ± 5.7 | 61.3 ± 3.6 |
|  | + R-VC | 79.4 ± 3.3 | 69.2 ± 7.3 | 65.1 ± 4.8 | **67.5 ± 5.9** | 39.9 ± 3.9 | 62.5 ± 6.5 |
|  | + UUVC | 77.9 ± 4.4 | 66.5 ± 2.6 | 67.1 ± 6.6 | 45.8 ± 3.6 | **68.6 ± 6.5** | 70.1 ± 4.6 |
|  | + Vevo2 | 78.3 ± 4.4 | 71.7 ± 6.5 | 68.7 ± 5.4 | 56.7 ± 6.3 | 62.9 ± 4.3 | **61.8 ± 3.0** |

- **The original model loses 16–43 points on converted speech**, most on R-VC (near chance, AUC 50–56%). Converted speech is mostly scored as PD: specificity falls from 90–96% to 13–60%.
- **Training on a VC system recovers much of the loss on that system** (to 62–87%; the exception is Vevo2 on dialogue, which stays at 62), but costs 1–8 points on original speech.
- **The gain mostly transfers to other VC systems, except UUVC.** On kNN-VC, CosyVoice, R-VC and ReadText Vevo2 speech, models trained on a different VC system almost always beat the original model. On ReadText UUVC, every model trained on another system scores below it (41–46 vs 53).

The fixed split (25 training / 12 test speakers, 7 HC and 5 PD) is in [`results/fixed_*`](results); with 12 test speakers it is too small to rank the models. All metrics, per recording and per segment, are in `results/*/results.md`, and `summary.json` also has the confusion matrices.

## Data and method

- **Data:** MDVR-KCL recordings with the examiner removed from the dialogues, cut into segments of up to 15 s (462 segments, shared separately as `data.tar.gz`). `data/metadata.csv` holds the fixed speaker split (70/30, stratified by label).
- **Features** ([`extract_features.py`](scripts/extract_features.py)): 16 kHz, loudness-normalised to −23 LUFS, frozen XLS-R 300M layer 7.
- **Classifier** ([`train_eval.py`](scripts/train_eval.py)):
  - Each segment is averaged over time, then classified with standardised L2 logistic regression (C = 0.01), with equal weight per speaker and class.
  - A recording's P(PD) is the mean over its segments, thresholded at 0.5.
  - `--cv` runs 5-fold speaker cross-validation instead of the fixed split.
  - `--augment` adds the training speakers' converted segments to training; test speakers are never added.
- **kNN-VC** ([`anonymize.py`](scripts/anonymize.py)):
  - Each participant has one fixed LibriSpeech target speaker, set in [`metadata/vc_metadata.csv`](metadata/vc_metadata.csv); the 37 targets are all different.
  - The matching set is all of the target speaker's LibriSpeech audio (8–30 min). [`metadata/knnvc_targets.csv`](metadata/knnvc_targets.csv) lists the target and matching-set length of each recording.
- **Other VC systems** ([`import_vc.py`](scripts/import_vc.py)): converted segments are shared separately as `vc_outputs.tar.gz` (one folder per system, all 462 segments) and mapped back to the original segments.

## Reproduce

```bash
pip install -r requirements.txt            # Python 3.14, torch/torchaudio 2.10
tar -xzvf data.tar.gz                      # -> data/
mkdir -p targets/librispeech                # LibriSpeech subsets holding the targets
for s in dev-clean test-clean train-clean-100 train-clean-360 train-other-500; do
  curl -fL https://www.openslr.org/resources/12/$s.tar.gz | tar -xz -C targets/librispeech; done

python scripts/anonymize.py --data_dir data --librispeech_dir targets/librispeech/LibriSpeech --out_dir anon/knnvc
mkdir -p anon/vc_outputs && tar -xzf vc_outputs.tar.gz -C anon/vc_outputs
VC="cosyvoice_vc r_vc uuvc vevo2_vc"
for m in $VC; do python scripts/import_vc.py --data_dir data --vc_dir anon/vc_outputs/outputs/$m --out_dir anon/$m; done

python scripts/extract_features.py --data_dir data --out_dir features
for m in knnvc $VC; do python scripts/extract_features.py --data_dir anon/$m --out_dir features_$m; done

T="original=features"; for m in knnvc $VC; do T="$T $m=features_$m"; done
for p in fixed cv; do
  cv=$([ $p = cv ] && echo --cv)
  python scripts/train_eval.py $cv --feat_dir features --out_dir results/${p}_original --test $T
  for m in knnvc $VC; do
    python scripts/train_eval.py $cv --feat_dir features --augment features_$m --out_dir results/${p}_aug_$m --test $T
  done
done
```

## References

- Gimeno-Gómez et al. (2025). *Unveiling Interpretability in Self-Supervised Speech Representations for Parkinson's Diagnosis.* arXiv:2412.02006.
- Franzreb et al. (2026). *Evaluating Parkinson's Disease Detection in Anonymized Speech.* arXiv:2603.07544.
- Baas, van Niekerk, Kamper (2023). *Voice Conversion With Just Nearest Neighbors.* Interspeech.
- Panayotov et al. (2015). *LibriSpeech: an ASR corpus based on public domain audio books.* ICASSP.
- Jaeger, Trivedi, Stadtschnitzer (2019). *MDVR-KCL.* Zenodo, doi:10.5281/zenodo.2867216.
