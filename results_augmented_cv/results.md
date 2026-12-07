Trained on `features` + `features_knnvc` (augmentation); 5-fold speaker cross-validation over all speakers, mean ± SD over 10 seeds. Logistic regression, metrics in %.

Per recording:

| Task | Test set | Accuracy | Macro-F1 | PD F1 | Sensitivity | Specificity | AUC | EER |
|---|---|---|---|---|---|---|---|---|
| ReadText | original | 83.8 ± 2.8 | 82.7 ± 3.1 | 78.4 ± 4.0 | 68.1 ± 4.6 | 95.7 ± 2.7 | 89.0 ± 4.7 | 19.7 ± 6.5 |
| ReadText | knnvc | 77.8 ± 3.8 | 77.5 ± 3.6 | 74.7 ± 3.1 | 75.0 ± 0.0 | 80.0 ± 6.7 | 80.4 ± 2.7 | 25.0 ± 0.0 |
| SpontaneousDialogue | original | 84.2 ± 2.9 | 83.3 ± 3.3 | 79.6 ± 4.4 | 74.7 ± 6.9 | 91.0 ± 1.5 | 86.1 ± 5.9 | 16.9 ± 5.5 |
| SpontaneousDialogue | knnvc | 76.7 ± 3.3 | 75.7 ± 3.3 | 70.9 ± 3.7 | 68.0 ± 2.8 | 82.9 ± 4.0 | 76.3 ± 3.4 | 26.7 ± 0.0 |

Per segment:

| Task | Test set | Accuracy | Macro-F1 | PD F1 | Sensitivity | Specificity | AUC | EER |
|---|---|---|---|---|---|---|---|---|
| ReadText | original | 82.7 ± 3.6 | 80.3 ± 4.2 | 73.4 ± 5.9 | 66.2 ± 6.5 | 92.1 ± 2.3 | 85.3 ± 5.5 | 21.7 ± 5.3 |
| ReadText | knnvc | 75.1 ± 3.7 | 73.5 ± 3.5 | 67.1 ± 3.3 | 69.6 ± 1.6 | 78.2 ± 5.9 | 76.5 ± 2.6 | 29.1 ± 0.7 |
| SpontaneousDialogue | original | 83.9 ± 3.0 | 83.3 ± 3.3 | 80.0 ± 4.4 | 74.1 ± 6.8 | 91.5 ± 1.9 | 88.4 ± 4.0 | 16.7 ± 3.1 |
| SpontaneousDialogue | knnvc | 77.5 ± 2.5 | 76.9 ± 2.6 | 73.0 ± 3.2 | 69.9 ± 4.0 | 83.5 ± 2.1 | 80.4 ± 2.7 | 24.6 ± 1.8 |
