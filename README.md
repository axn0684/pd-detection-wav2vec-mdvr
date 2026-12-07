# Parkinson's disease detection from original and anonymised speech (MDVR-KCL)

PD vs healthy-control (HC) detection on [MDVR-KCL](https://zenodo.org/records/2867216) phone recordings, before and after speaker anonymisation with kNN-VC ([Franzreb et al.](https://arxiv.org/abs/2603.07544)). The detector is logistic regression on frozen XLS-R layer-7 features ([Gimeno-Gómez et al.](https://arxiv.org/abs/2412.02006)). Two models are compared:
- **Original:** trained on original speech.
- **Augmented:** trained on original speech plus kNN-VC copies of the training speakers.

## Results

Macro-F1 (%) per recording. "Fixed split" trains on 25 speakers and tests on 12 (7 HC, 5 PD). "5-fold CV" covers all 37 speakers, with mean ± SD over 10 seeds.

| Task | Model | Fixed split: original | Fixed split: kNN-VC | 5-fold CV: original | 5-fold CV: kNN-VC |
|---|---|---|---|---|---|
| ReadText | Original | 91.6 | 74.8 | 83.9 ± 3.7 | 68.3 ± 4.1 |
| ReadText | Augmented | 91.6 | 74.8 | 82.7 ± 3.1 | **77.5 ± 3.6** |
| SpontaneousDialogue | Original | 83.3 | 65.7 | 81.8 ± 4.8 | 73.7 ± 4.0 |
| SpontaneousDialogue | Augmented | 83.3 | **83.3** | 83.3 ± 3.3 | 75.7 ± 3.3 |

- **The original model loses 8–18 points on converted speech.** Its scores shift towards PD, so many healthy controls are flagged: in cross-validation, specificity falls from 90–96% to 59–69%.
- **Augmentation recovers part of the loss at no cost on original speech.** In cross-validation, it gains 9 points on ReadText and 2 on dialogue. The fixed split, with only 12 test speakers, is too small to separate the models reliably.
- **Remaining errors on converted speech are mostly four PD speakers** (ID16, ID17, ID30, ID34).

Mean confusion matrices per recording, 5-fold CV (rows are true HC / true PD, columns are predicted HC / predicted PD):

| Task | Model | Tested on original | Tested on kNN-VC |
|---|---|---|---|
| ReadText | Original | [20.1 0.9] [4.7 11.3] | [12.3 8.7] [3.0 13.0] |
| ReadText | Augmented | [20.1 0.9] [5.1 10.9] | [16.8 4.2] [4.0 12.0] |
| SpontaneousDialogue | Original | [18.9 2.1] [4.1 10.9] | [14.5 6.5] [2.9 12.1] |
| SpontaneousDialogue | Augmented | [19.1 1.9] [3.8 11.2] | [17.4 3.6] [4.8 10.2] |

All metrics (per recording and per segment, with confusion matrices for both evaluations) are in `results*/results.md` and `summary.json`.

## Data and method

- **Data:** MDVR-KCL recordings with the examiner removed from the dialogues, cut into segments of up to 15 s (462 segments, shared separately as `data.tar.gz`). `data/metadata.csv` holds the fixed speaker split (70/30, stratified by label).
- **Features** ([`extract_features.py`](scripts/extract_features.py)): 16 kHz, loudness-normalised to −23 LUFS, frozen XLS-R 300M layer 7.
- **Classifier** ([`train_eval.py`](scripts/train_eval.py)):
  - Each segment is averaged over time, then classified with standardised L2 logistic regression (C = 0.01), with equal weight per speaker and class.
  - A recording's P(PD) is the mean over its segments, thresholded at 0.5.
  - `--cv` runs 5-fold speaker cross-validation instead of the fixed split.
  - `--augment` adds the training speakers' kNN-VC segments to training; test speakers are never added.
- **kNN-VC** ([`anonymize.py`](scripts/anonymize.py)):
  - Each recording is converted to one random same-gender LibriSpeech test-clean speaker (seed 0).
  - Gender labels are in [`metadata/speaker_gender.csv`](metadata/speaker_gender.csv), and the target of each recording is in [`metadata/knnvc_targets.csv`](metadata/knnvc_targets.csv).

## Reproduce

```bash
pip install -r requirements.txt            # Python 3.14, torch/torchaudio 2.10
tar -xzvf data.tar.gz                      # -> data/
mkdir -p targets/librispeech && curl -fL https://www.openslr.org/resources/12/test-clean.tar.gz | tar -xz -C targets/librispeech

python scripts/anonymize.py --data_dir data --target_dir targets/librispeech/LibriSpeech --out_dir anon/knnvc
python scripts/extract_features.py --data_dir data --out_dir features
python scripts/extract_features.py --data_dir anon/knnvc --out_dir features_knnvc

T="original=features knnvc=features_knnvc"
python scripts/train_eval.py --feat_dir features --out_dir results --test $T
python scripts/train_eval.py --feat_dir features --augment features_knnvc --out_dir results_augmented --test $T
python scripts/train_eval.py --cv --feat_dir features --out_dir results_cv --test $T
python scripts/train_eval.py --cv --feat_dir features --augment features_knnvc --out_dir results_augmented_cv --test $T
```

## References

- Gimeno-Gómez et al. (2025). *Unveiling Interpretability in Self-Supervised Speech Representations for Parkinson's Diagnosis.* arXiv:2412.02006.
- Franzreb et al. (2026). *Evaluating Parkinson's Disease Detection in Anonymized Speech.* arXiv:2603.07544.
- Baas, van Niekerk, Kamper (2023). *Voice Conversion With Just Nearest Neighbors.* Interspeech.
- Panayotov et al. (2015). *LibriSpeech: an ASR corpus based on public domain audio books.* ICASSP.
- Jaeger, Trivedi, Stadtschnitzer (2019). *MDVR-KCL.* Zenodo, doi:10.5281/zenodo.2867216.
