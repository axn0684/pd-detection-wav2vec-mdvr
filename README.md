# Parkinson's disease detection from speech with frozen wav2vec 2.0 (MDVR-KCL)

Baseline PD vs healthy-control (HC) classifier on the [MDVR-KCL](https://zenodo.org/records/2867216) phone-recording dataset. It uses frozen XLS-R (wav2vec 2.0) layer-7 features, following the `self_ssl` baseline of [Gimeno-Gómez et al., *Unveiling Interpretability in Self-Supervised Speech Representations for Parkinson's Diagnosis*](https://arxiv.org/abs/2412.02006).

## Results

Per-recording metrics (%), mean ± SD over 10 seeds of speaker-level stratified 5-fold cross-validation (37 speakers: 21 HC, 16 PD).

| Task | Model | Macro-F1 | PD F1 | Sensitivity | Specificity | AUC | EER |
|---|---|---|---|---|---|---|---|
| ReadText | Self-attention (`self_ssl`) | 83.4 ± 3.4 | 80.9 ± 3.8 | 79.4 ± 4.2 | 87.1 ± 4.5 | 89.4 ± 4.0 | 17.9 ± 3.5 |
| ReadText | Logistic regression | 83.6 ± 3.1 | 79.5 ± 4.1 | 69.4 ± 5.5 | 96.2 ± 3.0 | 89.8 ± 4.7 | 17.6 ± 3.4 |
| SpontaneousDialogue | Self-attention (`self_ssl`) | 78.8 ± 2.9 | 74.6 ± 4.0 | 72.0 ± 6.9 | 85.2 ± 3.5 | 82.7 ± 4.2 | 22.5 ± 4.3 |
| SpontaneousDialogue | Logistic regression | 78.9 ± 5.5 | 74.1 ± 7.2 | 69.3 ± 9.0 | 87.6 ± 4.0 | 82.2 ± 2.9 | 23.0 ± 4.5 |

The two classifiers perform the same, so on 37 speakers the attention head adds nothing over time-averaged features. Averaged over the 50 individual test folds (as in the paper), macro-F1 is similar but much noisier, e.g. 83.0 ± 12.3 for ReadText with the attention head.

Mean confusion matrices per seed (attention head, 0.5 threshold):

| ReadText | pred HC | pred PD |
|---|---|---|
| true HC (21) | 18.3 | 2.7 |
| true PD (16) | 3.3 | 12.7 |

| SpontaneousDialogue | pred HC | pred PD |
|---|---|---|
| true HC (21) | 17.9 | 3.1 |
| true PD (15) | 4.2 | 10.8 |

## Data

MDVR-KCL: 37 English speakers recorded on a smartphone at King's College Hospital, London (2017). There are two tasks, run as separate experiments:

- **ReadText**: everyone reads the same passage, "The North Wind and the Sun" (21 HC, 16 PD).
- **SpontaneousDialogue**: free conversation with the examiner (21 HC, 15 PD; ID18 has no recording).

Filenames encode `ID<NN>_<hc|pd>_<Hoehn&Yahr>_<UPDRS II-5>_<UPDRS III-18>.wav`. Only the HC/PD label is used here.

## Method

**Preprocessing and features** ([`scripts/extract_features.py`](scripts/extract_features.py))
1. Resample to 16 kHz.
2. Normalise loudness to −23 LUFS (EBU R128).
3. Cut into 30 s chunks with a 10 s hop. The tail shorter than a full chunk is dropped, leaving 426 ReadText and 423 dialogue chunks.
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
python scripts/extract_features.py --data_dir mdvr-kcl-dataset/26-29_09_2017_KCL --out_dir features
python scripts/train_eval.py --feat_dir features --out_dir results
```

Feature extraction takes about 1 minute and training/evaluation about 30 minutes on one RTX 5000 Ada GPU. Features take 2.5 GB (float16).

**Outputs in [`results/`](results/)**
- `results.md`: the table above.
- `summary.json`: all metrics, confusion matrices and per-fold F1.
- `<task>_recording_predictions.csv`: P(PD) for each model, seed, fold and recording.
- `<task>_chunk_predictions.csv`: the same at chunk level.

## Caveats

- **Small sample.** There are only 37 speakers, so a single recording moves F1 by about 5 points. The SD across seeds reflects fold-assignment variation only.
- **The model detects speech impairment, not PD as such.** Several PD patients have clinician-rated normal speech (UPDRS speech items = 0), and most errors are on these speakers.
- **Overlapping chunks are not independent samples.** All metrics are computed per recording.
- **The dialogue recordings include the examiner's voice.** No speaker separation is applied.
- **No external validation.** The results are cross-validated within MDVR-KCL only.

## Citation

- Gimeno-Gómez, D., Botelho, C., Pompili, A., Abad, A., Martínez-Hinarejos, C.-D. (2025). *Unveiling Interpretability in Self-Supervised Speech Representations for Parkinson's Diagnosis.* arXiv:2412.02006.
- Jaeger, H., Trivedi, D., Stadtschnitzer, M. (2019). *Mobile Device Voice Recordings at King's College London (MDVR-KCL) from both early and advanced Parkinson's disease patients and healthy controls.* Zenodo, doi:10.5281/zenodo.2867216.
