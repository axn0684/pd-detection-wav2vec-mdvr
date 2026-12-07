Trained on `features`; fixed split, tested on the val speakers. Logistic regression, metrics in %.

Per recording:

| Task | Test set | Accuracy | Macro-F1 | PD F1 | Sensitivity | Specificity | AUC | EER |
|---|---|---|---|---|---|---|---|---|
| ReadText | original | 91.7 | 91.6 | 90.9 | 100.0 | 85.7 | 97.1 | 14.3 |
| ReadText | knnvc | 75.0 | 74.8 | 76.9 | 100.0 | 57.1 | 88.6 | 28.6 |
| SpontaneousDialogue | original | 83.3 | 83.3 | 83.3 | 100.0 | 71.4 | 88.6 | 28.6 |
| SpontaneousDialogue | knnvc | 66.7 | 65.7 | 71.4 | 100.0 | 42.9 | 94.3 | 14.3 |

Per segment:

| Task | Test set | Accuracy | Macro-F1 | PD F1 | Sensitivity | Specificity | AUC | EER |
|---|---|---|---|---|---|---|---|---|
| ReadText | original | 90.6 | 89.8 | 87.1 | 90.0 | 90.9 | 96.6 | 10.0 |
| ReadText | knnvc | 74.1 | 74.1 | 73.2 | 100.0 | 60.0 | 85.3 | 27.3 |
| SpontaneousDialogue | original | 83.6 | 83.5 | 82.9 | 85.3 | 82.1 | 91.8 | 17.6 |
| SpontaneousDialogue | knnvc | 74.0 | 73.0 | 78.2 | 100.0 | 51.3 | 96.0 | 10.3 |
