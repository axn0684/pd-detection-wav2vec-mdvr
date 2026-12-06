Trained on `features` + `features_knnvc` (augmentation). Per-recording metrics (%), mean ± SD over 10 seeds of speaker-level 5-fold CV.

| Task | Test set | Model | Macro-F1 | PD F1 | Sensitivity | Specificity | AUC | EER |
|---|---|---|---|---|---|---|---|---|
| ReadText | knnvc | attn_head | 72.1 ± 4.9 | 68.0 ± 5.4 | 66.9 ± 5.9 | 77.1 ± 6.3 | 75.9 ± 3.6 | 30.2 ± 4.1 |
| ReadText | knnvc | logreg | 76.6 ± 4.5 | 72.0 ± 4.9 | 66.2 ± 3.2 | 86.2 ± 7.3 | 77.6 ± 2.6 | 29.6 ± 4.4 |
| ReadText | original | attn_head | 81.5 ± 4.3 | 78.0 ± 5.5 | 73.8 ± 7.1 | 88.6 ± 3.3 | 86.1 ± 5.1 | 21.0 ± 6.1 |
| ReadText | original | logreg | 82.8 ± 3.4 | 78.7 ± 4.5 | 69.4 ± 5.5 | 94.8 ± 2.7 | 88.2 ± 4.2 | 22.3 ± 4.2 |
| SpontaneousDialogue | knnvc | attn_head | 73.8 ± 5.6 | 69.9 ± 6.4 | 71.3 ± 8.3 | 76.7 ± 8.8 | 78.3 ± 2.9 | 27.4 ± 5.1 |
| SpontaneousDialogue | knnvc | logreg | 75.9 ± 5.7 | 71.9 ± 6.4 | 71.3 ± 6.3 | 80.5 ± 6.5 | 80.2 ± 3.3 | 25.0 ± 5.1 |
| SpontaneousDialogue | original | attn_head | 76.6 ± 3.9 | 72.9 ± 4.3 | 73.3 ± 4.4 | 80.0 ± 5.4 | 83.7 ± 3.3 | 24.6 ± 3.4 |
| SpontaneousDialogue | original | logreg | 75.1 ± 3.9 | 70.9 ± 4.3 | 70.7 ± 4.7 | 79.5 ± 5.5 | 82.3 ± 3.0 | 24.7 ± 4.3 |
