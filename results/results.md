Per-recording metrics (%), mean ± SD over 10 seeds of speaker-level 5-fold CV.

| Task | Test set | Model | Macro-F1 | PD F1 | Sensitivity | Specificity | AUC | EER |
|---|---|---|---|---|---|---|---|---|
| ReadText | knnvc | attn_head | 50.3 ± 6.1 | 62.6 ± 3.0 | 90.0 ± 5.3 | 25.7 ± 8.2 | 79.4 ± 3.6 | 28.3 ± 5.4 |
| ReadText | knnvc | logreg | 66.6 ± 4.3 | 68.3 ± 3.5 | 82.5 ± 4.0 | 54.8 ± 6.4 | 82.6 ± 2.7 | 23.2 ± 2.9 |
| ReadText | original | attn_head | 83.4 ± 3.4 | 80.9 ± 3.8 | 79.4 ± 4.2 | 87.1 ± 4.5 | 89.4 ± 4.0 | 17.9 ± 3.5 |
| ReadText | original | logreg | 83.6 ± 3.1 | 79.5 ± 4.1 | 69.4 ± 5.5 | 96.2 ± 3.0 | 89.8 ± 4.7 | 17.6 ± 3.4 |
| ReadText | resynth | attn_head | 44.6 ± 7.7 | 62.9 ± 2.5 | 96.2 ± 3.2 | 16.2 ± 9.3 | 83.9 ± 4.8 | 21.4 ± 5.2 |
| ReadText | resynth | logreg | 54.4 ± 5.8 | 65.3 ± 2.8 | 93.1 ± 2.0 | 29.5 ± 7.4 | 89.6 ± 3.2 | 17.2 ± 3.9 |
| SpontaneousDialogue | knnvc | attn_head | 44.3 ± 7.7 | 61.9 ± 3.3 | 97.3 ± 3.4 | 16.2 ± 8.8 | 79.2 ± 4.8 | 28.6 ± 5.2 |
| SpontaneousDialogue | knnvc | logreg | 52.2 ± 5.9 | 61.6 ± 3.3 | 88.0 ± 4.2 | 30.0 ± 8.1 | 77.2 ± 3.6 | 27.1 ± 5.7 |
| SpontaneousDialogue | original | attn_head | 77.0 ± 5.8 | 73.1 ± 6.0 | 72.0 ± 7.6 | 81.9 ± 10.2 | 85.3 ± 3.1 | 23.8 ± 6.2 |
| SpontaneousDialogue | original | logreg | 80.2 ± 3.6 | 76.0 ± 4.3 | 72.0 ± 5.3 | 87.6 ± 4.0 | 83.3 ± 3.3 | 21.9 ± 4.6 |
| SpontaneousDialogue | resynth | attn_head | 63.1 ± 6.1 | 66.5 ± 4.7 | 86.7 ± 8.3 | 47.1 ± 9.4 | 84.1 ± 5.0 | 22.8 ± 7.0 |
| SpontaneousDialogue | resynth | logreg | 70.8 ± 4.6 | 70.3 ± 4.6 | 82.7 ± 5.6 | 62.4 ± 4.7 | 83.4 ± 4.4 | 20.9 ± 3.3 |
