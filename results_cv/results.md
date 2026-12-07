Trained on `features`; 5-fold speaker cross-validation over all speakers, mean ± SD over 10 seeds. Logistic regression, metrics in %.

Per recording:

| Task | Test set | Accuracy | Macro-F1 | PD F1 | Sensitivity | Specificity | AUC | EER |
|---|---|---|---|---|---|---|---|---|
| ReadText | original | 84.9 ± 3.4 | 83.9 ± 3.7 | 80.1 ± 4.8 | 70.6 ± 5.9 | 95.7 ± 2.7 | 90.2 ± 4.8 | 17.0 ± 5.9 |
| ReadText | knnvc | 68.4 ± 4.0 | 68.3 ± 4.1 | 69.0 ± 3.6 | 81.2 ± 4.2 | 58.6 ± 5.5 | 85.3 ± 2.8 | 23.9 ± 2.9 |
| SpontaneousDialogue | original | 82.8 ± 4.3 | 81.8 ± 4.8 | 77.6 ± 6.5 | 72.7 ± 10.2 | 90.0 ± 2.7 | 84.9 ± 6.1 | 17.4 ± 5.4 |
| SpontaneousDialogue | knnvc | 73.9 ± 4.0 | 73.7 ± 4.0 | 71.9 ± 4.7 | 80.7 ± 8.0 | 69.0 ± 5.1 | 80.6 ± 3.7 | 24.8 ± 2.4 |

Per segment:

| Task | Test set | Accuracy | Macro-F1 | PD F1 | Sensitivity | Specificity | AUC | EER |
|---|---|---|---|---|---|---|---|---|
| ReadText | original | 82.7 ± 4.2 | 80.1 ± 5.0 | 72.8 ± 7.0 | 64.4 ± 7.7 | 93.1 ± 2.9 | 85.8 ± 5.5 | 20.3 ± 5.5 |
| ReadText | knnvc | 66.7 ± 2.0 | 66.5 ± 2.0 | 63.7 ± 2.3 | 80.3 ± 3.7 | 59.0 ± 2.2 | 81.2 ± 3.1 | 27.5 ± 2.3 |
| SpontaneousDialogue | original | 81.6 ± 3.4 | 80.7 ± 3.8 | 76.6 ± 5.3 | 69.5 ± 7.9 | 91.0 ± 1.9 | 87.2 ± 4.0 | 17.1 ± 3.6 |
| SpontaneousDialogue | knnvc | 76.1 ± 3.5 | 75.9 ± 3.5 | 74.4 ± 3.9 | 80.0 ± 5.6 | 73.0 ± 4.8 | 82.5 ± 3.3 | 23.4 ± 3.3 |
