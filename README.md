# Parkinson's disease detection from original and anonymised speech (MDVR-KCL)

PD vs healthy-control (HC) detection on the [MDVR-KCL](https://zenodo.org/records/2867216) phone-recording dataset, before and after speaker anonymisation. The detector is logistic regression on time-averaged frozen XLS-R (wav2vec 2.0) layer-7 features, following the feature setup of [Gimeno-Gómez et al.](https://arxiv.org/abs/2412.02006). Speech is anonymised with kNN-VC, following [Franzreb et al.](https://arxiv.org/abs/2603.07544). The converted speech is used both as a test set and as training data augmentation.

The pipeline has four steps:

1. **Examiner removal:** the examiner's voice is cut out of the dialogue recordings ([`diarize_dialogue.py`](scripts/diarize_dialogue.py)).
2. **Features:** frozen XLS-R layer 7 on 30 s chunks ([`extract_features.py`](scripts/extract_features.py)).
3. **Baseline:** PD detection on original speech ([`train_eval.py`](scripts/train_eval.py)).
4. **Anonymisation:** each recording is converted to a LibriSpeech target voice with kNN-VC ([`anonymize.py`](scripts/anonymize.py)). A second model is trained on original plus converted speech (VC as data augmentation), and both models are tested on original and converted speech ([`train_eval.py`](scripts/train_eval.py)).

## Results

All values are per-recording metrics (%) of the logistic-regression detector, mean ± SD over 10 seeds of speaker-level stratified 5-fold cross-validation (37 speakers: 21 HC, 16 PD).

### Baseline: original speech

| Task | Macro-F1 | PD F1 | Sensitivity | Specificity | AUC | EER |
|---|---|---|---|---|---|---|
| ReadText | 83.6 ± 3.1 | 79.5 ± 4.1 | 69.4 ± 5.5 | 96.2 ± 3.0 | 89.8 ± 4.7 | 17.6 ± 3.4 |
| SpontaneousDialogue | 80.2 ± 3.6 | 76.0 ± 4.3 | 72.0 ± 5.3 | 87.6 ± 4.0 | 83.3 ± 3.3 | 21.9 ± 4.6 |

- **Dialogue results use the recordings with the examiner removed.** Before removal, dialogue macro-F1 was 78.9. The change is within one SD, so the detector was not relying on the examiner's voice.
- **Per-fold scores are much noisier.** Averaged over the 50 individual test folds, macro-F1 is similar but varies far more: 82.9 ± 12.7 for ReadText and 79.7 ± 14.2 for dialogue.

Mean confusion matrices per seed (0.5 threshold):

| ReadText | pred HC | pred PD |
|---|---|---|
| true HC (21) | 20.2 | 0.8 |
| true PD (16) | 4.9 | 11.1 |

| SpontaneousDialogue | pred HC | pred PD |
|---|---|---|
| true HC (21) | 18.4 | 2.6 |
| true PD (15) | 4.2 | 10.8 |

### Anonymised speech: kNN-VC

Two models, each tested on original speech and on the same speakers' kNN-VC conversions (macro-F1):

| Task | Model | Tested on original | Tested on kNN-VC |
|---|---|---|---|
| ReadText | Original: trained on original speech | **83.6 ± 3.1** | 66.6 ± 4.3 |
| ReadText | Augmented: trained on original + kNN-VC speech | 82.8 ± 3.4 | **76.6 ± 4.5** |
| SpontaneousDialogue | Original: trained on original speech | **80.2 ± 3.6** | 52.2 ± 5.9 |
| SpontaneousDialogue | Augmented: trained on original + kNN-VC speech | 75.1 ± 3.9 | **75.9 ± 5.7** |

- **The original model fails on converted speech.**
  - Macro-F1 drops by 17 points on ReadText and 28 on dialogue.
  - AUC stays at 83 and 77, so the scores still rank PD above HC; they are just pushed towards PD.
  - At the 0.5 threshold, the model flags 82–88% of PD recordings but clears only 30–55% of HC recordings.
- **VC augmentation makes the detector work on converted speech.** The augmented model reaches 76.6 (ReadText) and 75.9 (dialogue) on kNN-VC speech, gains of 10 and 24 points, with balanced sensitivity (66–71%) and specificity (81–86%).
- **The cost on original speech depends on the task.**
  - ReadText loses 0.8 points (83.6 → 82.8), well within one SD.
  - Dialogue loses 5.1 points (80.2 → 75.1), slightly more than one SD.
- **The gain is mostly calibration, not better ranking.**
  - On converted speech, the augmented model's AUC (77.6 ReadText, 80.2 dialogue) is about the same as the original model's (82.6, 77.2).
  - Augmentation moves converted speech's scores back to a usable threshold rather than recovering lost PD information.
  - With augmentation, converted ReadText still scores 6 points below original ReadText, while dialogue scores the same on both.

Mean confusion matrices per seed for the augmented model (0.5 threshold), on original and kNN-VC speech:

| ReadText | pred HC (original) | pred PD (original) | pred HC (kNN-VC) | pred PD (kNN-VC) |
|---|---|---|---|---|
| true HC (21) | 19.9 | 1.1 | 18.1 | 2.9 |
| true PD (16) | 4.9 | 11.1 | 5.4 | 10.6 |

| SpontaneousDialogue | pred HC (original) | pred PD (original) | pred HC (kNN-VC) | pred PD (kNN-VC) |
|---|---|---|---|---|
| true HC (21) | 16.7 | 4.3 | 16.9 | 4.1 |
| true PD (15) | 4.4 | 10.6 | 4.3 | 10.7 |

On kNN-VC speech, the augmented model makes about 2 more errors per seed on ReadText (8.3 vs 6.0, mostly controls flagged as PD) and the same number on dialogue (8.4 vs 8.7).

Full metrics are in [`results/results.md`](results/results.md) (original model) and [`results_augmented/results.md`](results_augmented/results.md) (augmented model).

## Data

MDVR-KCL: 37 English speakers recorded on a smartphone at King's College Hospital, London (2017). There are two tasks, run as separate experiments:

- **ReadText**: everyone reads the same passage, "The North Wind and the Sun" (21 HC, 16 PD).
- **SpontaneousDialogue**: free conversation with the examiner (21 HC, 15 PD; ID18 has no recording).

Filenames encode `ID<NN>_<hc|pd>_<Hoehn&Yahr>_<UPDRS II-5>_<UPDRS III-18>.wav`. Only the HC/PD label is used for detection. MDVR-KCL ships no speaker gender, so the gender labels needed for target selection are in [`metadata/speaker_gender.csv`](metadata/speaker_gender.csv).

kNN-VC targets come from [LibriSpeech](https://www.openslr.org/12/) test-clean: 40 speakers (20 female, 20 male) reading audiobooks, with about 8 min each.

## Pipeline

### 1. Examiner removal (dialogue only)

[`scripts/diarize_dialogue.py`](scripts/diarize_dialogue.py) cuts the examiner out of every dialogue recording. The examiner is the same person in every recording, and that shared voice is what identifies them.

1. **Find speech** with Silero VAD.
2. **Embed** the speech in 1.5 s windows (0.5 s hop) with SpeechBrain ECAPA-TDNN (`spkrec-ecapa-voxceleb`).
3. **Find the examiner's voice.** The windows of each recording are clustered into two speakers. The examiner is the cluster that recurs across recordings, and these clusters are averaged into one examiner prototype.
4. **Label each window** as examiner if its cosine similarity to the prototype exceeds 0.25. The similarities fall into two groups (participant about 0, examiner about 0.5), and 0.25 is the dip between them. Frame labels are smoothed over 0.5 s.
5. **Cut each examiner turn** and put 1 s of silence in its place. A turn is examiner speech with no participant speech in between.

**Effect:**
- On average 24 s of examiner speech is removed per recording (range 0–56 s), which shortens recordings from 143 s to 118 s. The shortest processed recording is 56 s, and ID33 has no examiner speech.
- The removed speech has one consistent pitch across recordings (median 127 Hz, IQR 122–134 Hz), as expected from a single examiner.
- The result was checked by listening to the processed recordings.

**Outputs:**
- The script writes `mdvr-kcl-dataset/processed/`, with the cleaned dialogue next to a link to the unchanged ReadText folder (read speech has no examiner). All later steps read this copy.
- The segment and per-recording logs are tracked in [`results/diarization_segments.csv`](results/diarization_segments.csv) and [`results/diarization_recordings.csv`](results/diarization_recordings.csv).

### 2. Features

[`scripts/extract_features.py`](scripts/extract_features.py), the same for original and anonymised audio:

1. Resample to 16 kHz.
2. Normalise loudness to −23 LUFS (EBU R128).
3. Cut into 30 s chunks with a 10 s hop. The tail shorter than a full chunk is dropped, leaving 426 ReadText chunks (5–18 per recording) and 333 dialogue chunks (3–16 per recording).
4. Run frozen XLS-R 300M (`torchaudio.pipelines.WAV2VEC2_XLSR_300M`) and keep transformer layer 7, giving 1024 dimensions per 20 ms frame (1,499 frames per chunk). The layer was fixed in advance, following Gimeno-Gómez et al.

### 3. Classifiers and evaluation

[`scripts/train_eval.py`](scripts/train_eval.py)

**Classifier**
- **Logistic regression:** each 30 s chunk is averaged over time into one 1024-dimensional vector, standardised on the training fold, and classified with L2 logistic regression (C = 0.01, not tuned). Training takes seconds.
- **Loss weights** give every speaker, and both classes, equal total weight.
- **Normalisation:** Gimeno-Gómez et al. normalise features with the median and SD of healthy-control frames (Eq. 3). That is a per-dimension shift and scale, which the standardisation absorbs after time-averaging, so it is not applied separately.

**Evaluation**
- **Training samples are 30 s chunks; predictions are per recording.** A recording's prediction is the average of its chunks' P(PD), thresholded at 0.5.
- **Folds are split by speaker** (`StratifiedGroupKFold`, 5 folds), so no speaker appears in both train and test.
- **There are 10 seeds;** each seed reshuffles the fold assignment and the model initialisation.
- **Metrics:** for each seed, metrics are computed over all out-of-fold recording predictions, then reported as mean ± SD across seeds. The EER is threshold-free.
- **Test sets.** `--test name=feature_dir` scores each trained model on the same held-out chunks in every test set (here original and kNN-VC), normalised with the training fold's healthy-control statistics. All conditions therefore share the same folds.
- **VC augmentation.** `--augment feature_dir` adds the training speakers' converted chunks to every training fold. Each training speaker then appears twice, once in their own voice and once in a LibriSpeech target voice. Held-out speakers are never added, so no test speaker's audio is seen in any voice. The healthy-control statistics and speaker weights are computed over the combined training set, and each speaker still carries equal total weight.

### 4. Anonymisation with kNN-VC

[`scripts/anonymize.py`](scripts/anonymize.py). The conversion follows Franzreb et al.

**Conversion**
- **kNN-VC** ([Baas et al.](https://github.com/bshall/knn-vc)): each WavLM-Large layer-6 frame of the source (20 ms) is replaced by the mean of its 4 nearest frames (cosine similarity) in the target speaker's matching set. The result is vocoded with the prematched HiFi-GAN.
- **Input:** the processed dataset (ReadText plus examiner-free dialogue), resampled to 16 kHz and loudness-normalised to −23 LUFS. Each recording is converted as a whole, before chunking.
- **Long recordings:** WavLM runs on 30 s pieces with 2 s of context on each side, because full attention over a 3-minute recording does not fit in GPU memory. Frame counts match whole-file extraction exactly (mean cosine similarity 0.97).
- **Output:** the output is normalised to −23 LUFS and written at 16 kHz, in the same layout as the dataset. Output lengths are within 20 ms of the input.

**Target speaker selection**
- **Pool:** the 40 LibriSpeech test-clean speakers (20 female, 20 male). They are unseen by the vocoder, which was trained on train-clean-100. Each target's matching set is all of its test-clean audio (8.0–8.3 min, above kNN-VC's ~5 min minimum).
- **Rule:** for every recording, a target of the same gender as the participant is drawn uniformly at random (seed 0). Each recording gets its own draw, so a participant's ReadText and dialogue recordings usually get different targets.
- **Why:** this follows the paper. Its preliminary experiments found same-gender selection best for PD detection, and matching targets by condition (HC or PD) did not help.
- **Not matched:** age, accent and pitch.

**Resulting assignment:**

| | Female participants | Male participants |
|---|---|---|
| Recordings converted | 44 | 29 |
| Targets in pool | 20 | 20 |
| Targets used | 19 | 17 |

Each target is used for 1–6 recordings. Only 5 of the 37 participants got the same target for both tasks.

**Which participant maps to which LibriSpeech speaker:** [`metadata/knnvc_targets.csv`](metadata/knnvc_targets.csv), one row per converted recording:

| Column | Meaning |
|---|---|
| `speaker`, `group`, `speaker_gender` | MDVR-KCL participant, HC/PD, gender |
| `task`, `source_file` | Task and recording |
| `librispeech_speaker`, `librispeech_gender` | LibriSpeech test-clean speaker ID (see its `SPEAKERS.TXT`) and gender |
| `librispeech_minutes` | Size of that target's matching set |
| `duration_in_s`, `duration_out_s` | Recording length before and after conversion |

**Models,** both trained and tested with [`train_eval.py`](scripts/train_eval.py) on the same folds:
- **Original:** trained on original speech.
- **Augmented:** trained on original speech plus the kNN-VC conversions of the same training speakers (`--augment`).
- Both are tested on original speech and on kNN-VC speech.

## Reproduce

```bash
pip install -r requirements.txt            # tested with Python 3.14, torch/torchaudio 2.10
bash scripts/download_data.sh              # -> mdvr-kcl-dataset/26-29_09_2017_KCL (606 MB, MD5 checked)

# 1. examiner removal -> mdvr-kcl-dataset/processed (Silero VAD is fetched through torch.hub)
python scripts/diarize_dialogue.py --data_dir mdvr-kcl-dataset/26-29_09_2017_KCL --out_dir mdvr-kcl-dataset/processed

# 2. anonymisation (kNN-VC weights are fetched through torch.hub)
mkdir -p targets/librispeech && curl -fL https://www.openslr.org/resources/12/test-clean.tar.gz | tar -xz -C targets/librispeech
python scripts/anonymize.py --data_dir mdvr-kcl-dataset/processed \
    --target_dir targets/librispeech/LibriSpeech --out_dir anon/knnvc

# 3. features
python scripts/extract_features.py --data_dir mdvr-kcl-dataset/processed --out_dir features
python scripts/extract_features.py --data_dir anon/knnvc --out_dir features_knnvc

# 4. original model (baseline) and augmented model, both tested on original and kNN-VC speech
python scripts/train_eval.py --feat_dir features --out_dir results \
    --test original=features knnvc=features_knnvc
python scripts/train_eval.py --feat_dir features --augment features_knnvc --out_dir results_augmented \
    --test original=features knnvc=features_knnvc
```

Approximate runtimes on one RTX 5000 Ada GPU:

| Step | Time |
|---|---|
| Examiner removal | ~3 min |
| kNN-VC conversion | ~2 min |
| Each feature extraction | ~1 min (2.2 GB of float16 features per set) |
| Training: original model / augmented model | ~15 / ~30 s (CPU) |

A new conversion writes its target log to `anon/knnvc/conversion_log.csv`. The run reported here is tracked as `metadata/knnvc_targets.csv`.

## Outputs

| Path | Contents |
|---|---|
| [`results/`](results/) | Original model: trained on original speech; tested on original and kNN-VC speech |
| [`results_augmented/`](results_augmented/) | Augmented model: trained on original + kNN-VC speech; tested on original and kNN-VC speech |
| `*/results.md` | All metrics per task, test set and model |
| `*/summary.json` | Metrics, confusion matrices and per-fold F1 |
| `*/<task>_recording_predictions.csv` | P(PD) for each test set, model, seed, fold and recording |
| `*/<task>_chunk_predictions.csv` | The same at chunk level |
| `results/diarization_segments.csv` | Examiner and participant speech segments in each dialogue recording |
| `results/diarization_recordings.csv` | Per dialogue recording: duration before and after, speech per speaker, turns removed |
| `metadata/knnvc_targets.csv` | Participant → LibriSpeech target speaker for each converted recording |
| `metadata/speaker_gender.csv` | Participant gender, used for target selection |

Audio, features and target corpora stay out of git (`mdvr-kcl-dataset/`, `anon/`, `features*/`, `targets/`).

## Citation

- Gimeno-Gómez, D., Botelho, C., Pompili, A., Abad, A., Martínez-Hinarejos, C.-D. (2025). *Unveiling Interpretability in Self-Supervised Speech Representations for Parkinson's Diagnosis.* arXiv:2412.02006.
- Franzreb, C., Teixeira, F., Luks, B., Möller, S., Abad, A. (2026). *Evaluating Parkinson's Disease Detection in Anonymized Speech: A Performance and Acoustic Analysis.* arXiv:2603.07544.
- Baas, M., van Niekerk, B., Kamper, H. (2023). *Voice Conversion With Just Nearest Neighbors.* Interspeech.
- Panayotov, V., Chen, G., Povey, D., Khudanpur, S. (2015). *LibriSpeech: an ASR corpus based on public domain audio books.* ICASSP.
- Jaeger, H., Trivedi, D., Stadtschnitzer, M. (2019). *Mobile Device Voice Recordings at King's College London (MDVR-KCL) from both early and advanced Parkinson's disease patients and healthy controls.* Zenodo, doi:10.5281/zenodo.2867216.
