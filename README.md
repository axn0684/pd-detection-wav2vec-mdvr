# Parkinson's disease detection from original and anonymised speech (MDVR-KCL)

PD vs healthy-control (HC) detection on [MDVR-KCL](https://zenodo.org/records/2867216) phone recordings, before and after speaker anonymisation by voice conversion (VC), following [Franzreb et al.](https://arxiv.org/abs/2603.07544). The detector is logistic regression on frozen XLS-R layer-7 features ([Gimeno-Gómez et al.](https://arxiv.org/abs/2412.02006)). Each model is trained on ReadText and dialogue segments together and tested on original speech and on five VC systems: kNN-VC (run here) and CosyVoice, R-VC, UUVC and Vevo2 (converted by a team member). Models compared:
- **Original:** trained on original speech.
- **VC only:** trained on one VC system's copies of the training speakers, without original speech.
- **Original + CosyVoice:** original speech plus CosyVoice copies (VC as data augmentation); CosyVoice only has the best average.

## Results

Macro-F1 (%) per recording, 5-fold speaker cross-validation over all 37 speakers, mean ± SD over 10 seeds. Rows are the training set, columns the test speech; the last column is the average over the six test sets.

| Trained on | Original | kNN-VC | CosyVoice | R-VC | UUVC | Vevo2 | Avg. |
|---|---|---|---|---|---|---|---|
| Original | 82.6 ± 3.5 | 61.8 ± 2.5 | 66.6 ± 3.7 | 44.8 ± 3.0 | 59.6 ± 2.9 | 57.5 ± 4.2 | 62.1 |
| kNN-VC only | 73.1 ± 5.7 | 77.0 ± 3.2 | 69.5 ± 4.2 | 60.6 ± 4.9 | 36.8 ± 1.7 | 58.9 ± 5.7 | 62.6 |
| CosyVoice only | 73.2 ± 3.4 | 71.3 ± 3.0 | 78.1 ± 3.4 | 63.7 ± 4.7 | 36.1 ± 0.4 | 67.2 ± 6.1 | 64.9 |
| R-VC only | 68.7 ± 6.5 | 66.1 ± 5.5 | 68.3 ± 5.5 | 68.5 ± 5.4 | 40.7 ± 3.1 | 68.7 ± 4.9 | 63.5 |
| UUVC only | 59.7 ± 3.5 | 67.2 ± 6.1 | 55.7 ± 5.0 | 59.1 ± 6.7 | 68.0 ± 4.2 | 65.1 ± 5.9 | 62.5 |
| Vevo2 only | 65.7 ± 5.1 | 55.2 ± 5.0 | 62.0 ± 5.8 | 53.2 ± 4.0 | 38.1 ± 2.8 | 68.0 ± 4.9 | 57.0 |
| Original + CosyVoice | **82.6 ± 3.7** | **72.8 ± 3.6** | **80.4 ± 2.0** | 56.9 ± 4.0 | 45.3 ± 6.6 | **73.4 ± 5.2** | **68.6** |

- **The original model loses 16–38 points on converted speech** (82.6 on original), most on R-VC (45, AUC 54%). Converted speech is mostly scored as PD: specificity falls from 89% to 18–62%.
- **Training on converted speech only** gives 68–78 on the same VC system but 60–73 on original speech. Models trained on other systems call almost all UUVC speech healthy (sensitivity 0–5%, macro-F1 36–41), although AUC stays at 68–69%.
- **Original + CosyVoice** keeps 82.6 on original speech and is best on four of six test sets, but stays weak on R-VC (57) and UUVC (45).

The fixed split (25 training / 12 test speakers, 7 HC and 5 PD) is in `results/mixed_fixed_*`; with 12 test speakers it is too small to rank the models. Separate per-task models, each augmented with every VC system, are in `results/{fixed,cv}_*`. All metrics, per recording and per segment, are in `results/*/results.md`, and `summary.json` also has the confusion matrices.

## Data and method

- **Data:** MDVR-KCL recordings with the examiner removed from the dialogues, cut into segments of up to 15 s (462 segments, shared separately as `data.tar.gz`). `data/metadata.csv` holds the fixed speaker split (70/30, stratified by label).
- **Features** ([`extract_features.py`](scripts/extract_features.py)): 16 kHz, loudness-normalised to −23 LUFS, frozen XLS-R 300M layer 7.
- **Classifier** ([`train_eval.py`](scripts/train_eval.py)):
  - Each segment is averaged over time, then classified with standardised L2 logistic regression (C = 0.01), with equal weight per speaker and class.
  - A recording's P(PD) is the mean over its segments, thresholded at 0.5.
  - `--cv` runs 5-fold speaker cross-validation instead of the fixed split; `--tasks Mixed` pools both tasks into one model.
  - `--augment` adds the training speakers' converted segments to training; test speakers are never added. Passing VC features as `--feat_dir` trains on converted speech only.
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
    python scripts/train_eval.py $cv --tasks Mixed --feat_dir features_$m --out_dir results/mixed_${p}_only_$m --test $T
  done
  python scripts/train_eval.py $cv --tasks Mixed --feat_dir features --out_dir results/mixed_${p}_original --test $T
  python scripts/train_eval.py $cv --tasks Mixed --feat_dir features --augment features_cosyvoice_vc --out_dir results/mixed_${p}_aug_cosyvoice_vc --test $T
done
```

## References

- Gimeno-Gómez et al. (2025). *Unveiling Interpretability in Self-Supervised Speech Representations for Parkinson's Diagnosis.* arXiv:2412.02006.
- Franzreb et al. (2026). *Evaluating Parkinson's Disease Detection in Anonymized Speech.* arXiv:2603.07544.
- Baas, van Niekerk, Kamper (2023). *Voice Conversion With Just Nearest Neighbors.* Interspeech.
- Panayotov et al. (2015). *LibriSpeech: an ASR corpus based on public domain audio books.* ICASSP.
- Jaeger, Trivedi, Stadtschnitzer (2019). *MDVR-KCL.* Zenodo, doi:10.5281/zenodo.2867216.
