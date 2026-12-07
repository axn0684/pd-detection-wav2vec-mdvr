# Parkinson's disease detection from original and anonymised speech (MDVR-KCL)

PD vs healthy-control (HC) detection on the [MDVR-KCL](https://zenodo.org/records/2867216) phone recordings, before and after speaker anonymisation with kNN-VC. The detector is logistic regression on frozen XLS-R layer-7 features ([Gimeno-Gómez et al.](https://arxiv.org/abs/2412.02006)). The anonymisation follows [Franzreb et al.](https://arxiv.org/abs/2603.07544), and the converted speech is used both as a test set and as training data augmentation.

## Results

Two evaluations on the same segments:
- **Fixed split:** train on 25 speakers, test on the 12 val speakers.
- **5-fold cross-validation:** speaker folds stratified by label over all 37 speakers, repeated with 10 seeds.

### Fixed split

12 test speakers (7 HC, 5 PD). One recording changes recording-level macro-F1 by about 8 points, so small differences are noise.

**Macro-F1 (%), per recording / per segment**

| Task | Model | Tested on original | Tested on kNN-VC |
|---|---|---|---|
| ReadText | Original: trained on original | **91.6 / 89.8** | 74.8 / 74.1 |
| ReadText | Augmented: trained on original + kNN-VC | 91.6 / 92.3 | **74.8 / 75.1** |
| SpontaneousDialogue | Original: trained on original | **83.3 / 83.5** | 65.7 / 73.0 |
| SpontaneousDialogue | Augmented: trained on original + kNN-VC | 83.3 / 90.4 | **83.3 / 87.7** |

- **On original speech,** every val PD speaker is detected. The only errors are healthy controls flagged as PD: 1 of 7 for ReadText and 2 of 7 for dialogue.
- **The original model fails on converted speech mostly through a score shift.** AUC stays high (89 for ReadText, 94 for dialogue), but more controls cross the threshold: 3 of 7 for ReadText and 4 of 7 for dialogue.
- **VC augmentation recovers dialogue fully** (83.3 on converted speech, the same as on original). ReadText doesn't change at recording level, and the augmented model also scores better per segment on original speech.

**Confusion matrices** (counts on the val split; rows are true HC / true PD, columns are predicted HC / predicted PD):

| Task | Model | Test set | Per recording | Per segment |
|---|---|---|---|---|
| ReadText | Original | original | [6 1] [0 5] | [50 5] [3 27] |
| ReadText | Original | kNN-VC | [4 3] [0 5] | [33 22] [0 30] |
| ReadText | Augmented | original | [6 1] [0 5] | [52 3] [3 27] |
| ReadText | Augmented | kNN-VC | [4 3] [0 5] | [36 19] [2 28] |
| SpontaneousDialogue | Original | original | [5 2] [0 5] | [32 7] [5 29] |
| SpontaneousDialogue | Original | kNN-VC | [3 4] [0 5] | [20 19] [0 34] |
| SpontaneousDialogue | Augmented | original | [5 2] [0 5] | [33 6] [1 33] |
| SpontaneousDialogue | Augmented | kNN-VC | [5 2] [0 5] | [33 6] [3 31] |

Full metrics (sensitivity, specificity, AUC, EER): [`results/results.md`](results/results.md) (original model) and [`results_augmented/results.md`](results_augmented/results.md) (augmented model).

### 5-fold cross-validation

All 37 speakers (21 HC, 16 PD), mean ± SD over 10 seeds.

**Macro-F1 (%), per recording / per segment**

| Task | Model | Tested on original | Tested on kNN-VC |
|---|---|---|---|
| ReadText | Original | **83.9 ± 3.7 / 80.1 ± 5.0** | 68.3 ± 4.1 / 66.5 ± 2.0 |
| ReadText | Augmented | 82.7 ± 3.1 / 80.3 ± 4.2 | **77.5 ± 3.6 / 73.5 ± 3.5** |
| SpontaneousDialogue | Original | **81.8 ± 4.8 / 80.7 ± 3.8** | 73.7 ± 4.0 / 75.9 ± 3.5 |
| SpontaneousDialogue | Augmented | 83.3 ± 3.3 / 83.3 ± 3.3 | **75.7 ± 3.3 / 76.9 ± 2.6** |

- **On converted speech, the original model drops 16 points (ReadText) and 8 (dialogue) per recording.** It flags many healthy controls as PD: specificity falls from 90–96% to 59–69%.
- **Augmentation recovers 9 points on ReadText and 2 on dialogue** on converted speech, with no cost on original speech (within one SD).
- **Errors on converted speech concentrate on four PD speakers (ID16, ID17, ID30, ID34).** The augmented model misses all four in every seed, which is why some of its kNN-VC SDs are 0. On dialogue it also misses ID02 in 7 of 10 seeds. The original model misses mostly the same speakers.

**Mean confusion matrices per seed** (per recording; rows are true HC / true PD, columns are predicted HC / predicted PD):

| Task | Model | Tested on original | Tested on kNN-VC |
|---|---|---|---|
| ReadText | Original | [20.1 0.9] [4.7 11.3] | [12.3 8.7] [3.0 13.0] |
| ReadText | Augmented | [20.1 0.9] [5.1 10.9] | [16.8 4.2] [4.0 12.0] |
| SpontaneousDialogue | Original | [18.9 2.1] [4.1 10.9] | [14.5 6.5] [2.9 12.1] |
| SpontaneousDialogue | Augmented | [19.1 1.9] [3.8 11.2] | [17.4 3.6] [4.8 10.2] |

Full metrics: [`results_cv/results.md`](results_cv/results.md) and [`results_augmented_cv/results.md`](results_augmented_cv/results.md).

## Data

- **Segments:** MDVR-KCL recordings (37 English speakers) with the examiner removed from the dialogues, cut into segments of up to 15 s. There are 462 segments: 267 ReadText and 195 SpontaneousDialogue. They are shared separately as `data.tar.gz`.
- **Split:** `data/metadata.csv` (`audio_path, speech_type, label, speaker_id, split`) holds a speaker-level 70/30 split stratified by label. The val split is the test set, and nothing is tuned on it.
- **Gender labels** for target selection are in [`metadata/speaker_gender.csv`](metadata/speaker_gender.csv), since MDVR-KCL ships none.
- **kNN-VC targets:** [LibriSpeech](https://www.openslr.org/12/) test-clean, 20 female and 20 male speakers with about 8 min each.

## Method

**Features** ([`extract_features.py`](scripts/extract_features.py)): resample each segment to 16 kHz, normalise loudness to −23 LUFS, and keep frozen XLS-R 300M layer 7.

**Classifier and evaluation** ([`train_eval.py`](scripts/train_eval.py))
- **Classifier:** each segment is averaged over time, standardised, and classified with L2 logistic regression (C = 0.01). Loss weights give every speaker and both classes equal weight.
- **Predictions:** a recording's P(PD) is the mean over its segments, thresholded at 0.5. Metrics are reported per recording and per segment.
- **`--cv`** replaces the fixed split with 5-fold speaker cross-validation (`StratifiedGroupKFold`), repeated with 10 seeds. Metrics are pooled per seed and reported as mean ± SD.
- **`--test`** scores the model on the val speakers in several test sets (original and kNN-VC).
- **`--augment`** adds the training speakers' kNN-VC segments to the training set. Val speakers are never added, in either voice.

**kNN-VC anonymisation** ([`anonymize.py`](scripts/anonymize.py))
- **Conversion:** each WavLM-Large layer-6 frame is replaced by the mean of its 4 nearest frames in the target speaker's audio, then vocoded with the prematched HiFi-GAN ([Baas et al.](https://github.com/bshall/knn-vc)).
- **Target selection:** each recording gets one random LibriSpeech test-clean speaker of the same gender (seed 0), shared by all its segments. Test-clean speakers are unseen by the vocoder.
- **Mapping:** which participant got which target is in [`metadata/knnvc_targets.csv`](metadata/knnvc_targets.csv).

## Reproduce

```bash
pip install -r requirements.txt            # Python 3.14, torch/torchaudio 2.10
tar -xzvf data.tar.gz                      # -> data/ (segments + metadata.csv)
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

The pipeline takes a few minutes on one GPU; training takes seconds. Audio, features and target corpora are not tracked.

## Citation

- Gimeno-Gómez, D., et al. (2025). *Unveiling Interpretability in Self-Supervised Speech Representations for Parkinson's Diagnosis.* arXiv:2412.02006.
- Franzreb, C., et al. (2026). *Evaluating Parkinson's Disease Detection in Anonymized Speech: A Performance and Acoustic Analysis.* arXiv:2603.07544.
- Baas, M., van Niekerk, B., Kamper, H. (2023). *Voice Conversion With Just Nearest Neighbors.* Interspeech.
- Panayotov, V., et al. (2015). *LibriSpeech: an ASR corpus based on public domain audio books.* ICASSP.
- Jaeger, H., Trivedi, D., Stadtschnitzer, M. (2019). *Mobile Device Voice Recordings at King's College London (MDVR-KCL).* Zenodo, doi:10.5281/zenodo.2867216.
