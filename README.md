# Parkinson's disease detection from original and anonymised speech (MDVR-KCL)

PD vs healthy-control (HC) detection on the [MDVR-KCL](https://zenodo.org/records/2867216) phone-recording dataset, before and after speaker anonymisation. The detector uses frozen XLS-R (wav2vec 2.0) layer-7 features with the `self_ssl` head of [Gimeno-Gómez et al.](https://arxiv.org/abs/2412.02006). Anonymisation follows [Franzreb et al.](https://arxiv.org/abs/2603.07544): speech is converted with kNN-VC, and the detector is evaluated on the converted speech.

The pipeline has four steps:

1. **Examiner removal:** the examiner's voice is cut out of the dialogue recordings ([`diarize_dialogue.py`](scripts/diarize_dialogue.py)).
2. **Features:** frozen XLS-R layer 7 on 30 s chunks ([`extract_features.py`](scripts/extract_features.py)).
3. **Baseline:** PD detection on original speech ([`train_eval.py`](scripts/train_eval.py)).
4. **Anonymisation:** kNN-VC with LibriSpeech target speakers, then PD detection on the converted speech ([`anonymize.py`](scripts/anonymize.py), [`train_eval.py`](scripts/train_eval.py)).

## Results

All values are per-recording metrics (%), mean ± SD over 10 seeds of speaker-level stratified 5-fold cross-validation (37 speakers: 21 HC, 16 PD).

### Baseline: original speech

| Task | Model | Macro-F1 | PD F1 | Sensitivity | Specificity | AUC | EER |
|---|---|---|---|---|---|---|---|
| ReadText | Self-attention (`self_ssl`) | 83.4 ± 3.4 | 80.9 ± 3.8 | 79.4 ± 4.2 | 87.1 ± 4.5 | 89.4 ± 4.0 | 17.9 ± 3.5 |
| ReadText | Logistic regression | 83.6 ± 3.1 | 79.5 ± 4.1 | 69.4 ± 5.5 | 96.2 ± 3.0 | 89.8 ± 4.7 | 17.6 ± 3.4 |
| SpontaneousDialogue | Self-attention (`self_ssl`) | 77.0 ± 5.8 | 73.1 ± 6.0 | 72.0 ± 7.6 | 81.9 ± 10.2 | 85.3 ± 3.1 | 23.8 ± 6.2 |
| SpontaneousDialogue | Logistic regression | 80.2 ± 3.6 | 76.0 ± 4.3 | 72.0 ± 5.3 | 87.6 ± 4.0 | 83.3 ± 3.3 | 21.9 ± 4.6 |

- **The two classifiers perform the same within noise,** so on 37 speakers the attention head adds nothing over time-averaged features.
- **Dialogue results use the recordings with the examiner removed.** Before removal, dialogue macro-F1 was 78.8 (attention head) and 78.9 (logistic regression). The change is within one SD, so the classifiers were not relying on the examiner's voice.
- **Per-fold scores are much noisier.** Averaged over the 50 individual test folds, as in the paper, macro-F1 is similar but varies far more, e.g. 83.0 ± 12.3 for ReadText with the attention head.

Mean confusion matrices per seed (attention head, 0.5 threshold):

| ReadText | pred HC | pred PD |
|---|---|---|
| true HC (21) | 18.3 | 2.7 |
| true PD (16) | 3.3 | 12.7 |

| SpontaneousDialogue | pred HC | pred PD |
|---|---|---|
| true HC (21) | 17.2 | 3.8 |
| true PD (15) | 4.2 | 10.8 |

### Anonymised speech: kNN-VC

Macro-F1, given as attention head / logistic regression:

| Task | Anonymiser | PDD-O: train original, test anonymised | PDD-A: train and test anonymised | Train anonymised, test original |
|---|---|---|---|---|
| ReadText | None | **83.4 ± 3.4 / 83.6 ± 3.1** | — | — |
| ReadText | kNN-VCr | 44.6 ± 7.7 / 54.4 ± 5.8 | 86.8 ± 4.1 / 87.0 ± 2.9 | 82.4 ± 4.8 / 79.4 ± 3.8 |
| ReadText | kNN-VC | 50.3 ± 6.1 / 66.6 ± 4.3 | **69.4 ± 4.4 / 74.1 ± 4.0** | 70.3 ± 5.3 / 76.2 ± 3.8 |
| SpontaneousDialogue | None | **77.0 ± 5.8 / 80.2 ± 3.6** | — | — |
| SpontaneousDialogue | kNN-VCr | 63.1 ± 6.1 / 70.8 ± 4.6 | 81.8 ± 4.3 / 83.1 ± 2.7 | 81.0 ± 4.6 / 78.3 ± 5.2 |
| SpontaneousDialogue | kNN-VC | 44.3 ± 7.7 / 52.2 ± 5.9 | **72.4 ± 5.7 / 70.1 ± 4.8** | 68.8 ± 9.6 / 67.0 ± 3.3 |

kNN-VC converts each recording to a LibriSpeech target voice. kNN-VCr resynthesises the recording without changing the voice. PDD-O and PDD-A are the evaluation settings of Franzreb et al.

- **A detector trained on original speech fails on anonymised speech, mostly through a shift in its scores.**
  - On kNN-VC speech, macro-F1 falls to 44–67, but AUC stays at 77–83 (79–90 on kNN-VCr). The scores still rank PD above HC; they are just pushed towards PD.
  - At the 0.5 threshold, sensitivity is therefore 82–97% and specificity only 16–55%.
  - Resynthesised audio is clean and wideband, unlike the phone recordings the detector was trained on, and even that alone breaks the threshold.
- **Retraining on anonymised speech recovers part of the loss.**
  - With kNN-VC, PDD-A is 10–14 points below the original baseline on ReadText and 5–10 points below on dialogue.
  - Franzreb et al. lost only 3–7 points on Spanish corpora with same-language targets. Here the English LibriSpeech targets differ from MDVR-KCL in accent, recording conditions and probably age.
- **Resynthesis alone keeps the PD information.** Trained and tested on kNN-VCr speech, the detector matches or beats the original baseline (86.8 / 87.0 on ReadText, 81.8 / 83.1 on dialogue). The loss under kNN-VC therefore comes from the voice conversion, not from the WavLM features or the vocoder.

Full metrics for every test set are in [`results/results.md`](results/results.md) (trained on original speech), [`results_knnvc/results.md`](results_knnvc/results.md) and [`results_resynth/results.md`](results_resynth/results.md).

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
- Removal was not checked by ear.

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

**Classifiers**
- **Self-attention (`self_ssl`)**: single-head self-attention → mean over time → LayerNorm → Swish → Linear(1024→2), about 4.2M parameters. It is trained with AdamW (lr 4e-4), cosine decay over 5 epochs, batch size 8 and cross-entropy, as in the paper.
- **Logistic regression**: time-averaged features → standardise → L2 logistic regression (C = 0.01, not tuned).
- **Shared settings:** both classifiers standardise features with the median and SD of healthy-control frames in the training fold (Gimeno-Gómez et al., Eq. 3). Both also weight the loss so every speaker, and both classes, carry equal total weight.

**Evaluation**
- **Training samples are 30 s chunks; predictions are per recording.** A recording's prediction is the average of its chunks' P(PD), thresholded at 0.5.
- **Folds are split by speaker** (`StratifiedGroupKFold`, 5 folds), so no speaker appears in both train and test.
- **There are 10 seeds;** each seed reshuffles the fold assignment and the model initialisation.
- **Metrics:** for each seed, metrics are computed over all out-of-fold recording predictions, then reported as mean ± SD across seeds. The EER is threshold-free.
- **Separate train and test sets.** `--test name=feature_dir` scores each trained model on the same held-out chunks in every test set, normalised with the training set's healthy-control statistics. All conditions therefore share the same folds.

### 4. Anonymisation with kNN-VC

[`scripts/anonymize.py`](scripts/anonymize.py), following Franzreb et al.

**Conversion**
- **kNN-VC** ([Baas et al.](https://github.com/bshall/knn-vc)): each WavLM-Large layer-6 frame of the source (20 ms) is replaced by the mean of its 4 nearest frames (cosine similarity) in the target speaker's matching set. The result is vocoded with the prematched HiFi-GAN.
- **kNN-VCr** (`--mode resynth`): the source's own WavLM features go straight to the vocoder, without voice conversion. It shows how much is lost in the WavLM + vocoder round trip alone.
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

**Which participant maps to which LibriSpeech speaker:** [`results_knnvc/target_assignment.csv`](results_knnvc/target_assignment.csv), one row per converted recording:

| Column | Meaning |
|---|---|
| `speaker`, `group`, `speaker_gender` | MDVR-KCL participant, HC/PD, gender |
| `task`, `source_file` | Task and recording |
| `librispeech_speaker`, `librispeech_gender` | LibriSpeech test-clean speaker ID (see its `SPEAKERS.TXT`) and gender |
| `librispeech_minutes` | Size of that target's matching set |
| `duration_in_s`, `duration_out_s` | Recording length before and after conversion |

**Evaluation settings,** run with [`train_eval.py`](scripts/train_eval.py) `--test`:
- **PDD-O:** train on original speech, test on original, kNN-VC and kNN-VCr speech.
- **PDD-A:** train and test on anonymised speech. Each anonymised-trained model is also tested on original speech.

## Reproduce

```bash
pip install -r requirements.txt            # tested with Python 3.14, torch/torchaudio 2.10
bash scripts/download_data.sh              # -> mdvr-kcl-dataset/26-29_09_2017_KCL (606 MB, MD5 checked)

# 1. examiner removal -> mdvr-kcl-dataset/processed (Silero VAD is fetched through torch.hub)
python scripts/diarize_dialogue.py --data_dir mdvr-kcl-dataset/26-29_09_2017_KCL --out_dir mdvr-kcl-dataset/processed

# 2. anonymisation (kNN-VC weights are fetched through torch.hub)
mkdir -p targets/librispeech && curl -fL https://www.openslr.org/resources/12/test-clean.tar.gz | tar -xz -C targets/librispeech
python scripts/anonymize.py --mode knnvc --data_dir mdvr-kcl-dataset/processed \
    --target_dir targets/librispeech/LibriSpeech --out_dir anon/knnvc
python scripts/anonymize.py --mode resynth --data_dir mdvr-kcl-dataset/processed --out_dir anon/resynth

# 3. features
python scripts/extract_features.py --data_dir mdvr-kcl-dataset/processed --out_dir features
python scripts/extract_features.py --data_dir anon/knnvc --out_dir features_knnvc
python scripts/extract_features.py --data_dir anon/resynth --out_dir features_resynth

# 4. baseline + PDD-O: train on original, test on all three
python scripts/train_eval.py --feat_dir features --out_dir results \
    --test original=features knnvc=features_knnvc resynth=features_resynth
#    PDD-A: train on anonymised, test on anonymised and original
python scripts/train_eval.py --feat_dir features_knnvc --out_dir results_knnvc --test knnvc=features_knnvc original=features
python scripts/train_eval.py --feat_dir features_resynth --out_dir results_resynth --test resynth=features_resynth original=features
```

Approximate runtimes on one RTX 5000 Ada GPU:

| Step | Time |
|---|---|
| Examiner removal | ~3 min |
| Each conversion | 1–2 min |
| Each feature extraction | ~1 min (2.2 GB of float16 features per set) |
| Each training run | ~20 min |

`anon/knnvc/conversion_log.csv` is the untracked copy of `target_assignment.csv`.

## Outputs

| Path | Contents |
|---|---|
| [`results/`](results/) | Trained on original speech; tested on original, kNN-VC and kNN-VCr speech |
| [`results_knnvc/`](results_knnvc/), [`results_resynth/`](results_resynth/) | Trained on kNN-VC / kNN-VCr speech; tested on that speech and on original speech |
| `*/results.md` | All metrics per task, test set and model |
| `*/summary.json` | Metrics, confusion matrices and per-fold F1 |
| `*/<task>_recording_predictions.csv` | P(PD) for each test set, model, seed, fold and recording |
| `*/<task>_chunk_predictions.csv` | The same at chunk level |
| `results/diarization_segments.csv` | Examiner and participant speech segments in each dialogue recording |
| `results/diarization_recordings.csv` | Per dialogue recording: duration before and after, speech per speaker, turns removed |
| `results_knnvc/target_assignment.csv` | Participant → LibriSpeech target speaker for each converted recording |
| `metadata/speaker_gender.csv` | Participant gender, used for target selection |

Audio, features and target corpora stay out of git (`mdvr-kcl-dataset/`, `anon/`, `features*/`, `targets/`).

## Citation

- Gimeno-Gómez, D., Botelho, C., Pompili, A., Abad, A., Martínez-Hinarejos, C.-D. (2025). *Unveiling Interpretability in Self-Supervised Speech Representations for Parkinson's Diagnosis.* arXiv:2412.02006.
- Franzreb, C., Teixeira, F., Luks, B., Möller, S., Abad, A. (2026). *Evaluating Parkinson's Disease Detection in Anonymized Speech: A Performance and Acoustic Analysis.* arXiv:2603.07544.
- Baas, M., van Niekerk, B., Kamper, H. (2023). *Voice Conversion With Just Nearest Neighbors.* Interspeech.
- Panayotov, V., Chen, G., Povey, D., Khudanpur, S. (2015). *LibriSpeech: an ASR corpus based on public domain audio books.* ICASSP.
- Jaeger, H., Trivedi, D., Stadtschnitzer, M. (2019). *Mobile Device Voice Recordings at King's College London (MDVR-KCL) from both early and advanced Parkinson's disease patients and healthy controls.* Zenodo, doi:10.5281/zenodo.2867216.
