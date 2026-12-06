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

### PD detection on anonymised speech (kNN-VC)

Per-recording macro-F1 (%), mean ± SD over 10 seeds, given as attention head / logistic regression. The setup follows Franzreb et al. (see Method).

| Task | Anonymiser | PDD-O: train original, test anonymised | PDD-A: train and test anonymised | Train anonymised, test original |
|---|---|---|---|---|
| ReadText | None | **83.4 ± 3.4 / 83.6 ± 3.1** | — | — |
| ReadText | kNN-VCr | 44.6 ± 7.7 / 54.4 ± 5.8 | 86.8 ± 4.1 / 87.0 ± 2.9 | 82.4 ± 4.8 / 79.4 ± 3.8 |
| ReadText | kNN-VC | 50.3 ± 6.1 / 66.6 ± 4.3 | **69.4 ± 4.4 / 74.1 ± 4.0** | 70.3 ± 5.3 / 76.2 ± 3.8 |
| SpontaneousDialogue | None | **77.0 ± 5.8 / 80.2 ± 3.6** | — | — |
| SpontaneousDialogue | kNN-VCr | 63.1 ± 6.1 / 70.8 ± 4.6 | 81.8 ± 4.3 / 83.1 ± 2.7 | 81.0 ± 4.6 / 78.3 ± 5.2 |
| SpontaneousDialogue | kNN-VC | 44.3 ± 7.7 / 52.2 ± 5.9 | **72.4 ± 5.7 / 70.1 ± 4.8** | 68.8 ± 9.6 / 67.0 ± 3.3 |

- **A detector trained on original speech fails on anonymised speech, mostly through a shift in its scores.** On kNN-VC speech, macro-F1 falls to 44–67, but AUC stays at 77–83 (79–90 on kNN-VCr). The scores still rank PD above HC; they are just pushed towards PD, so at the 0.5 threshold sensitivity is 82–97% and specificity only 16–55%. Resynthesised (kNN-VCr) audio is clean and wideband, unlike the phone recordings the detector was trained on, and even that alone breaks the threshold.
- **Retraining on anonymised speech recovers part of the loss.** With kNN-VC, PDD-A is 10–14 points below the original baseline on ReadText and 5–10 points below on dialogue. Franzreb et al. lost 3–7 points on Spanish corpora with same-language targets. Here the English LibriSpeech targets differ from MDVR-KCL in accent, recording conditions and probably age.
- **Resynthesis alone keeps the PD information.** Trained and tested on kNN-VCr speech, the detector matches or beats the original baseline (86.8 / 87.0 on ReadText, 81.8 / 83.1 on dialogue). So the loss under kNN-VC comes from the voice conversion step, not from the WavLM features or the vocoder.

Full metrics are in [`results/results.md`](results/results.md) (trained on original speech), [`results_knnvc/results.md`](results_knnvc/results.md) and [`results_resynth/results.md`](results_resynth/results.md).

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
- With anonymised test sets, each trained model scores the same held-out chunks in every test set (original, kNN-VC, kNN-VCr), normalised with the training set's healthy-control statistics. All conditions therefore share the same folds.

**Anonymisation** ([`scripts/anonymize.py`](scripts/anonymize.py)), following [Franzreb et al., *Evaluating Parkinson's Disease Detection in Anonymized Speech*](https://arxiv.org/abs/2603.07544):
- **kNN-VC** ([Baas et al.](https://github.com/bshall/knn-vc)): each WavLM-Large layer-6 frame of the source is replaced by the mean of its 4 nearest frames (cosine) in the target speaker's matching set, then vocoded with the prematched HiFi-GAN.
- **Targets:** [LibriSpeech](https://www.openslr.org/12/) test-clean, 20 female and 20 male speakers with about 8 min each. These speakers are unseen by the vocoder, which was trained on train-clean-100. Each target's matching set is all of its test-clean audio.
- **Target selection:** for every recording, a random target of the same gender as the source (seed 0), as in the paper. MDVR-KCL ships no gender labels, so they are in [`metadata/speaker_gender.csv`](metadata/speaker_gender.csv).
- **kNN-VCr** (`--mode resynth`): the source's own WavLM features go straight to the vocoder, without voice conversion. It shows how much is lost in the WavLM + vocoder round trip alone.
- The input is the processed dataset (ReadText plus examiner-free dialogue), resampled to 16 kHz and loudness-normalised. WavLM runs on 30 s pieces with 2 s of context on each side, because full attention over a 3-minute recording does not fit in GPU memory.
- **PDD-O** trains on original speech and tests on anonymised speech. **PDD-A** trains and tests on anonymised speech.

## Reproduce

```bash
pip install -r requirements.txt            # tested with Python 3.14, torch/torchaudio 2.10
bash scripts/download_data.sh              # -> mdvr-kcl-dataset/26-29_09_2017_KCL (606 MB, MD5 checked)
python scripts/diarize_dialogue.py --data_dir mdvr-kcl-dataset/26-29_09_2017_KCL --out_dir mdvr-kcl-dataset/processed
python scripts/extract_features.py --data_dir mdvr-kcl-dataset/processed --out_dir features
python scripts/train_eval.py --feat_dir features --out_dir results
```

Anonymisation and the PDD-O / PDD-A runs:

```bash
mkdir -p targets/librispeech && curl -fL https://www.openslr.org/resources/12/test-clean.tar.gz | tar -xz -C targets/librispeech
python scripts/anonymize.py --mode knnvc --data_dir mdvr-kcl-dataset/processed \
    --target_dir targets/librispeech/LibriSpeech --out_dir anon/knnvc
python scripts/anonymize.py --mode resynth --data_dir mdvr-kcl-dataset/processed --out_dir anon/resynth
python scripts/extract_features.py --data_dir anon/knnvc --out_dir features_knnvc
python scripts/extract_features.py --data_dir anon/resynth --out_dir features_resynth

# PDD-O: train on original, test on all three (this also produces the baseline above)
python scripts/train_eval.py --feat_dir features --out_dir results \
    --test original=features knnvc=features_knnvc resynth=features_resynth
# PDD-A: train on anonymised, test on anonymised and original
python scripts/train_eval.py --feat_dir features_knnvc --out_dir results_knnvc --test knnvc=features_knnvc original=features
python scripts/train_eval.py --feat_dir features_resynth --out_dir results_resynth --test resynth=features_resynth original=features
```

Each conversion takes 1–2 minutes and each training run about 20 minutes. `anon/<mode>/conversion_log.csv` records the target chosen for each recording.

Examiner removal takes about 3 minutes (Silero VAD is fetched through `torch.hub`), feature extraction about 1 minute and training/evaluation about 30 minutes on one RTX 5000 Ada GPU. Features take 2.2 GB (float16).

**Outputs in [`results/`](results/)** (trained on original speech; [`results_knnvc/`](results_knnvc/) and [`results_resynth/`](results_resynth/) hold the same files for the PDD-A runs)
- `results.md`: all metrics per task, test set and model.
- `summary.json`: all metrics, confusion matrices and per-fold F1.
- `<task>_recording_predictions.csv`: P(PD) for each test set, model, seed, fold and recording.
- `<task>_chunk_predictions.csv`: the same at chunk level.
- `diarization_segments.csv`, `diarization_recordings.csv`: examiner/participant segments and per-recording durations from the examiner-removal step.

## Citation

- Gimeno-Gómez, D., Botelho, C., Pompili, A., Abad, A., Martínez-Hinarejos, C.-D. (2025). *Unveiling Interpretability in Self-Supervised Speech Representations for Parkinson's Diagnosis.* arXiv:2412.02006.
- Franzreb, C., Teixeira, F., Luks, B., Möller, S., Abad, A. (2026). *Evaluating Parkinson's Disease Detection in Anonymized Speech: A Performance and Acoustic Analysis.* arXiv:2603.07544.
- Baas, M., van Niekerk, B., Kamper, H. (2023). *Voice Conversion With Just Nearest Neighbors.* Interspeech.
- Panayotov, V., Chen, G., Povey, D., Khudanpur, S. (2015). *LibriSpeech: an ASR corpus based on public domain audio books.* ICASSP.
- Jaeger, H., Trivedi, D., Stadtschnitzer, M. (2019). *Mobile Device Voice Recordings at King's College London (MDVR-KCL) from both early and advanced Parkinson's disease patients and healthy controls.* Zenodo, doi:10.5281/zenodo.2867216.
