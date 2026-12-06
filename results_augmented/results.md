Trained on `features` + `features_knnvc` (augmentation). Logistic regression; per-recording metrics (%), mean ± SD over 10 seeds of speaker-level 5-fold CV.

| Task | Test set | Macro-F1 | PD F1 | Sensitivity | Specificity | AUC | EER |
|---|---|---|---|---|---|---|---|
| ReadText | knnvc | 76.6 ± 4.5 | 72.0 ± 4.9 | 66.2 ± 3.2 | 86.2 ± 7.3 | 77.6 ± 2.6 | 29.6 ± 4.4 |
| ReadText | original | 82.8 ± 3.4 | 78.7 ± 4.5 | 69.4 ± 5.5 | 94.8 ± 2.7 | 88.2 ± 4.2 | 22.3 ± 4.2 |
| SpontaneousDialogue | knnvc | 75.9 ± 5.7 | 71.9 ± 6.4 | 71.3 ± 6.3 | 80.5 ± 6.5 | 80.2 ± 3.3 | 25.0 ± 5.1 |
| SpontaneousDialogue | original | 75.1 ± 3.9 | 70.9 ± 4.3 | 70.7 ± 4.7 | 79.5 ± 5.5 | 82.3 ± 3.0 | 24.7 ± 4.3 |
