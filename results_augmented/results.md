Trained on `features` + `features_knnvc` (augmentation); fixed split, tested on the val speakers. Logistic regression, metrics in %.

Per recording:

| Task | Test set | Accuracy | Macro-F1 | PD F1 | Sensitivity | Specificity | AUC | EER |
|---|---|---|---|---|---|---|---|---|
| ReadText | original | 91.7 | 91.6 | 90.9 | 100.0 | 85.7 | 94.3 | 14.3 |
| ReadText | knnvc | 75.0 | 74.8 | 76.9 | 100.0 | 57.1 | 91.4 | 20.0 |
| SpontaneousDialogue | original | 83.3 | 83.3 | 83.3 | 100.0 | 71.4 | 85.7 | 20.0 |
| SpontaneousDialogue | knnvc | 83.3 | 83.3 | 83.3 | 100.0 | 71.4 | 91.4 | 14.3 |

Per segment:

| Task | Test set | Accuracy | Macro-F1 | PD F1 | Sensitivity | Specificity | AUC | EER |
|---|---|---|---|---|---|---|---|---|
| ReadText | original | 92.9 | 92.3 | 90.0 | 90.0 | 94.5 | 97.3 | 6.7 |
| ReadText | knnvc | 75.3 | 75.1 | 72.7 | 93.3 | 65.5 | 90.8 | 21.8 |
| SpontaneousDialogue | original | 90.4 | 90.4 | 90.4 | 97.1 | 84.6 | 94.6 | 12.8 |
| SpontaneousDialogue | knnvc | 87.7 | 87.7 | 87.3 | 91.2 | 84.6 | 94.7 | 11.8 |
