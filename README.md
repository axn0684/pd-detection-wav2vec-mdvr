# Parkinson's disease detection from original and anonymised speech (MDVR-KCL)

PD vs healthy-control (HC) detection on the [MDVR-KCL](https://zenodo.org/records/2867216) phone recordings, before and after speaker anonymisation with kNN-VC. The detector is logistic regression on frozen XLS-R layer-7 features ([Gimeno-Gómez et al.](https://arxiv.org/abs/2412.02006)). The anonymisation follows [Franzreb et al.](https://arxiv.org/abs/2603.07544), and the converted speech is used both as a test set and as training data augmentation.

## Results

Per-recording metrics (%), mean ± SD over 10 seeds of speaker-level 5-fold cross-validation (37 speakers: 21 HC, 16 PD).

**Baseline (original speech)**

| Task | Macro-F1 | PD F1 | Sensitivity | Specificity | AUC | EER |
|---|---|---|---|---|---|---|
| ReadText | 83.6 ± 3.1 | 79.5 ± 4.1 | 69.4 ± 5.5 | 96.2 ± 3.0 | 89.8 ± 4.7 | 17.6 ± 3.4 |
| SpontaneousDialogue | 80.2 ± 3.6 | 76.0 ± 4.3 | 72.0 ± 5.3 | 87.6 ± 4.0 | 83.3 ± 3.3 | 21.9 ± 4.6 |

**Anonymised speech (macro-F1)**

| Task | Model | Tested on original | Tested on kNN-VC |
|---|---|---|---|
| ReadText | Original: trained on original | **83.6 ± 3.1** | 66.6 ± 4.3 |
| ReadText | Augmented: trained on original + kNN-VC | 82.8 ± 3.4 | **76.6 ± 4.5** |
| SpontaneousDialogue | Original: trained on original | **80.2 ± 3.6** | 52.2 ± 5.9 |
| SpontaneousDialogue | Augmented: trained on original + kNN-VC | 75.1 ± 3.9 | **75.9 ± 5.7** |

- **The original model fails on converted speech.**
  - Macro-F1 drops by 17 points (ReadText) and 28 points (dialogue).
  - AUC stays at 83 and 77, so the scores still rank PD above HC. They are just shifted towards PD, and most HC recordings get flagged.
- **VC augmentation fixes most of this.** On converted speech, it gains 10 points (ReadText) and 24 points (dialogue). The cost on original speech is −0.8 for ReadText and −5.1 for dialogue.
- **The gain is mostly calibration.** The augmented model's AUC on converted speech (78–80) is about the same as the original model's. It moves the scores back to a usable threshold rather than recovering lost PD information.
- **Examiner removal doesn't change the baseline.** Dialogue macro-F1 was 78.9 before removal, within one SD of 80.2.

**Mean confusion matrices per seed** (0.5 threshold; e.g. HC→PD = healthy controls predicted as PD):

| Task | Model | Test set | HC→HC | HC→PD | PD→HC | PD→PD |
|---|---|---|---|---|---|---|
| ReadText | Original | original | 20.2 | 0.8 | 4.9 | 11.1 |
| ReadText | Original | kNN-VC | 11.5 | 9.5 | 2.8 | 13.2 |
| ReadText | Augmented | original | 19.9 | 1.1 | 4.9 | 11.1 |
| ReadText | Augmented | kNN-VC | 18.1 | 2.9 | 5.4 | 10.6 |
| SpontaneousDialogue | Original | original | 18.4 | 2.6 | 4.2 | 10.8 |
| SpontaneousDialogue | Original | kNN-VC | 6.3 | 14.7 | 1.8 | 13.2 |
| SpontaneousDialogue | Augmented | original | 16.7 | 4.3 | 4.4 | 10.6 |
| SpontaneousDialogue | Augmented | kNN-VC | 16.9 | 4.1 | 4.3 | 10.7 |

Full metrics: [`results/results.md`](results/results.md) (original model) and [`results_augmented/results.md`](results_augmented/results.md) (augmented model).

## Data

- **MDVR-KCL:** 37 English speakers recorded on a smartphone at King's College Hospital, London (2017). Each task is a separate experiment:
  - **ReadText:** "The North Wind and the Sun" (21 HC, 16 PD).
  - **SpontaneousDialogue:** free conversation with the examiner (21 HC, 15 PD; ID18 has no recording).
- **Gender labels** for target selection are in [`metadata/speaker_gender.csv`](metadata/speaker_gender.csv), since MDVR-KCL ships none.
- **kNN-VC targets:** [LibriSpeech](https://www.openslr.org/12/) test-clean, 20 female and 20 male speakers with about 8 min each.

## Method

**1. Examiner removal** ([`diarize_dialogue.py`](scripts/diarize_dialogue.py)), dialogue only. The examiner is the same person in every recording, which is how they are found.
1. Silero VAD finds speech, and SpeechBrain ECAPA-TDNN embeds it in 1.5 s windows.
2. The windows of each recording are clustered into two speakers. The cluster that recurs across recordings is averaged into an examiner voice profile.
3. Windows with cosine similarity above 0.25 to that profile are labelled examiner.
4. Each examiner turn is replaced by 1 s of silence.

This removes 24 s per recording on average (recordings go from 143 s to 118 s). The result was checked by listening. Segment logs are in [`results/diarization_*.csv`](results/).

**2. Features** ([`extract_features.py`](scripts/extract_features.py)): resample to 16 kHz, normalise loudness to −23 LUFS, cut into 30 s chunks with a 10 s hop, and keep frozen XLS-R 300M layer 7. This gives 426 ReadText and 333 dialogue chunks.

**3. Classifier and evaluation** ([`train_eval.py`](scripts/train_eval.py))
- **Classifier:** each chunk is averaged over time, standardised and classified with L2 logistic regression (C = 0.01). Loss weights give every speaker and both classes equal weight.
- **Prediction:** a recording's P(PD) is the mean over its chunks, thresholded at 0.5.
- **Folds:** split by speaker (`StratifiedGroupKFold`, 5 folds), repeated with 10 seeds that reshuffle the folds. Metrics are pooled per seed and reported as mean ± SD.
- **`--test`** scores each model on the same held-out chunks in several test sets.
- **`--augment`** adds the training speakers' kNN-VC chunks to every training fold. Held-out speakers are never added, in either voice.

**4. kNN-VC anonymisation** ([`anonymize.py`](scripts/anonymize.py))
- **Conversion:** each WavLM-Large layer-6 frame is replaced by the mean of its 4 nearest frames in the target speaker's audio, then vocoded with the prematched HiFi-GAN ([Baas et al.](https://github.com/bshall/knn-vc)).
- **Long recordings:** each recording is converted whole. WavLM runs on 30 s pieces with 2 s of overlap to fit in GPU memory.
- **Target selection:** for each recording, a random LibriSpeech test-clean speaker of the same gender (seed 0), as in Franzreb et al. Test-clean speakers are unseen by the vocoder. Age, accent and pitch are not matched.
- **Targets used:** 19 of 20 female and 17 of 20 male targets, each for 1–6 recordings.
- **Mapping:** which participant got which target is in [`metadata/knnvc_targets.csv`](metadata/knnvc_targets.csv), one row per recording.

## Reproduce

```bash
pip install -r requirements.txt            # Python 3.14, torch/torchaudio 2.10
bash scripts/download_data.sh              # MDVR-KCL -> mdvr-kcl-dataset/ (606 MB)
mkdir -p targets/librispeech && curl -fL https://www.openslr.org/resources/12/test-clean.tar.gz | tar -xz -C targets/librispeech

python scripts/diarize_dialogue.py --data_dir mdvr-kcl-dataset/26-29_09_2017_KCL --out_dir mdvr-kcl-dataset/processed
python scripts/anonymize.py --data_dir mdvr-kcl-dataset/processed --target_dir targets/librispeech/LibriSpeech --out_dir anon/knnvc
python scripts/extract_features.py --data_dir mdvr-kcl-dataset/processed --out_dir features
python scripts/extract_features.py --data_dir anon/knnvc --out_dir features_knnvc

T="original=features knnvc=features_knnvc"
python scripts/train_eval.py --feat_dir features --out_dir results --test $T
python scripts/train_eval.py --feat_dir features --augment features_knnvc --out_dir results_augmented --test $T
```

The whole pipeline takes about 10 minutes on one GPU; training takes seconds. Each results folder holds `results.md`, `summary.json` and per-recording and per-chunk predictions. Audio, features and target corpora are not tracked.

## Citation

- Gimeno-Gómez, D., et al. (2025). *Unveiling Interpretability in Self-Supervised Speech Representations for Parkinson's Diagnosis.* arXiv:2412.02006.
- Franzreb, C., et al. (2026). *Evaluating Parkinson's Disease Detection in Anonymized Speech: A Performance and Acoustic Analysis.* arXiv:2603.07544.
- Baas, M., van Niekerk, B., Kamper, H. (2023). *Voice Conversion With Just Nearest Neighbors.* Interspeech.
- Panayotov, V., et al. (2015). *LibriSpeech: an ASR corpus based on public domain audio books.* ICASSP.
- Jaeger, H., Trivedi, D., Stadtschnitzer, M. (2019). *Mobile Device Voice Recordings at King's College London (MDVR-KCL).* Zenodo, doi:10.5281/zenodo.2867216.
