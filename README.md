# Parkinson's disease detection from speech with frozen wav2vec 2.0 (MDVR-KCL)

Baseline PD vs healthy-control (HC) classifier on the [MDVR-KCL](https://zenodo.org/records/2867216) phone-recording dataset. It uses frozen XLS-R (wav2vec 2.0) layer-7 features, following the `self_ssl` baseline of [Gimeno-Gómez et al., *Unveiling Interpretability in Self-Supervised Speech Representations for Parkinson's Diagnosis*](https://arxiv.org/abs/2412.02006).

## Results

Per-recording metrics (%), mean ± SD over 10 seeds of speaker-level stratified 5-fold cross-validation (37 speakers: 21 HC, 16 PD).

| Task | Model | Macro-F1 | PD F1 | Sensitivity | Specificity | AUC | EER |
|---|---|---|---|---|---|---|---|
| ReadText | Self-attention (`self_ssl`) | 83.4 ± 3.4 | 80.9 ± 3.8 | 79.4 ± 4.2 | 87.1 ± 4.5 | 89.4 ± 4.0 | 17.9 ± 3.5 |
| ReadText | Logistic regression | 83.6 ± 3.1 | 79.5 ± 4.1 | 69.4 ± 5.5 | 96.2 ± 3.0 | 89.8 ± 4.7 | 17.6 ± 3.4 |
| SpontaneousDialogue | Self-attention (`self_ssl`) | 77.0 ± 5.8 | 73.1 ± 6.0 | 72.0 ± 7.6 | 81.9 ± 10.2 | 85.3 ± 3.1 | 23.8 ± 6.2 |
| SpontaneousDialogue | Logistic regression | 80.2 ± 3.6 | 76.0 ± 4.3 | 72.0 ± 5.3 | 87.6 ± 4.0 | 83.3 ± 3.3 | 21.9 ± 4.6 |

The two classifiers perform the same within noise, so on 37 speakers the attention head adds nothing over time-averaged features. Dialogue results use the recordings with the examiner removed. Before removal they were within one SD of these (macro-F1 78.8 attention head, 78.9 logistic regression), so the classifiers were not relying on the examiner's voice. Averaged over the 50 individual test folds (as in the paper), macro-F1 is similar but much noisier, e.g. 83.0 ± 12.3 for ReadText with the attention head.

Mean confusion matrices per seed (attention head, 0.5 threshold):

| ReadText | pred HC | pred PD |
|---|---|---|
| true HC (21) | 18.3 | 2.7 |
| true PD (16) | 3.3 | 12.7 |

| SpontaneousDialogue | pred HC | pred PD |
|---|---|---|
| true HC (21) | 17.2 | 3.8 |
| true PD (15) | 4.2 | 10.8 |

## Data

MDVR-KCL: 37 English speakers recorded on a smartphone at King's College Hospital, London (2017). There are two tasks, run as separate experiments:

- **ReadText**: everyone reads the same passage, "The North Wind and the Sun" (21 HC, 16 PD).
- **SpontaneousDialogue**: free conversation with the examiner (21 HC, 15 PD; ID18 has no recording). The examiner's speech is removed before feature extraction (see Method).

Filenames encode `ID<NN>_<hc|pd>_<Hoehn&Yahr>_<UPDRS II-5>_<UPDRS III-18>.wav`. Only the HC/PD label is used here.

## Method

**Examiner removal, dialogue only** ([`scripts/diarize_dialogue.py`](scripts/diarize_dialogue.py))

Every dialogue recording also contains the examiner, who is the same person throughout the dataset. That shared voice is what identifies them.
1. Silero VAD finds speech regions.
2. The speech is cut into 1.5 s windows (0.5 s hop) and embedded with SpeechBrain ECAPA-TDNN (`spkrec-ecapa-voxceleb`).
3. The windows of each recording are clustered into two speakers. The examiner's voice is the cluster that recurs across recordings, and their centroids are averaged into one examiner prototype.
4. Each window is labelled examiner if its cosine similarity to the prototype exceeds 0.25. The similarities are bimodal (participant about 0, examiner about 0.5), and 0.25 is the dip between them. Frame labels are smoothed over 0.5 s.
5. Each examiner turn (examiner speech with no participant speech in between) is replaced by 1 s of silence.

This removes 24 s of examiner speech per recording on average (0–56 s), shortening recordings from 143 s to 118 s on average; the shortest is 56 s. ID33 has no examiner speech. The removed speech has one consistent pitch across recordings (median 127 Hz, IQR 122–134 Hz), as expected from a single examiner. The script writes the processed dialogue next to a link to the unchanged ReadText folder, and the feature step reads that copy. Per-segment and per-recording logs are in [`results/diarization_segments.csv`](results/diarization_segments.csv) and [`results/diarization_recordings.csv`](results/diarization_recordings.csv).

**Preprocessing and features** ([`scripts/extract_features.py`](scripts/extract_features.py))
1. Resample to 16 kHz.
2. Normalise loudness to −23 LUFS (EBU R128).
3. Cut into 30 s chunks with a 10 s hop. The tail shorter than a full chunk is dropped, leaving 426 ReadText and 333 dialogue chunks.
4. Run frozen XLS-R 300M (`torchaudio.pipelines.WAV2VEC2_XLSR_300M`) and keep transformer layer 7, giving 1024 dimensions per 20 ms frame. The layer was fixed in advance, following the paper.

**Classifiers** ([`scripts/train_eval.py`](scripts/train_eval.py))
- **Self-attention (`self_ssl`)**: single-head self-attention → mean over time → LayerNorm → Swish → Linear(1024→2), about 4.2M parameters. Trained with AdamW (lr 4e-4), cosine decay over 5 epochs, batch size 8 and cross-entropy, as in the paper.
- **Logistic regression**: time-averaged features → standardise → L2 logistic regression (C = 0.01, not tuned).
- Both classifiers use features standardised with the median and SD of healthy-control frames in the training fold (paper Eq. 3). Both also use loss weights that give every speaker, and both classes, equal total weight.

**Evaluation**
- Folds are split by speaker (`StratifiedGroupKFold`, 5 folds), so no speaker appears in both train and test.
- 10 seeds; each seed reshuffles the fold assignment and the model initialisation.
- Each recording's prediction is the average of its chunks' P(PD), thresholded at 0.5.
- For each seed, metrics are computed over all out-of-fold recording predictions, then reported as mean ± SD across seeds. The EER is threshold-free.

## Reproduce

```bash
pip install -r requirements.txt            # tested with Python 3.14, torch/torchaudio 2.10
bash scripts/download_data.sh              # -> mdvr-kcl-dataset/26-29_09_2017_KCL (606 MB, MD5 checked)
python scripts/diarize_dialogue.py --data_dir mdvr-kcl-dataset/26-29_09_2017_KCL --out_dir mdvr-kcl-dataset/processed
python scripts/extract_features.py --data_dir mdvr-kcl-dataset/processed --out_dir features
python scripts/train_eval.py --feat_dir features --out_dir results
```

Examiner removal takes about 3 minutes (Silero VAD is fetched through `torch.hub`), feature extraction about 1 minute and training/evaluation about 30 minutes on one RTX 5000 Ada GPU. Features take 2.2 GB (float16).

**Outputs in [`results/`](results/)**
- `results.md`: the table above.
- `summary.json`: all metrics, confusion matrices and per-fold F1.
- `<task>_recording_predictions.csv`: P(PD) for each model, seed, fold and recording.
- `<task>_chunk_predictions.csv`: the same at chunk level.
- `diarization_segments.csv`, `diarization_recordings.csv`: examiner/participant segments and per-recording durations from the examiner-removal step.

## Citation

- Gimeno-Gómez, D., Botelho, C., Pompili, A., Abad, A., Martínez-Hinarejos, C.-D. (2025). *Unveiling Interpretability in Self-Supervised Speech Representations for Parkinson's Diagnosis.* arXiv:2412.02006.
- Jaeger, H., Trivedi, D., Stadtschnitzer, M. (2019). *Mobile Device Voice Recordings at King's College London (MDVR-KCL) from both early and advanced Parkinson's disease patients and healthy controls.* Zenodo, doi:10.5281/zenodo.2867216.
