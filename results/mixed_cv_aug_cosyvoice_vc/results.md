Trained on `features` + `features_cosyvoice_vc` (augmentation); 5-fold speaker cross-validation over all speakers, mean ± SD over 10 seeds. Logistic regression, metrics in %.

Per recording:

| Task | Test set | Accuracy | Macro-F1 | PD F1 | Sensitivity | Specificity | AUC | EER |
|---|---|---|---|---|---|---|---|---|
| Mixed | original | 83.3 ± 3.5 | 82.6 ± 3.7 | 79.3 ± 4.6 | 75.8 ± 5.7 | 88.8 ± 3.0 | 88.7 ± 2.5 | 15.8 ± 3.1 |
| Mixed | knnvc | 73.6 ± 3.4 | 72.8 ± 3.6 | 68.4 ± 4.9 | 67.7 ± 7.3 | 77.9 ± 2.8 | 82.2 ± 3.0 | 25.0 ± 4.1 |
| Mixed | cosyvoice_vc | 81.0 ± 2.0 | 80.4 ± 2.0 | 76.9 ± 2.3 | 74.8 ± 3.3 | 85.5 ± 3.1 | 87.0 ± 2.7 | 20.7 ± 3.4 |
| Mixed | r_vc | 57.0 ± 4.0 | 56.9 ± 4.0 | 57.2 ± 4.0 | 67.7 ± 6.5 | 49.0 ± 6.3 | 64.9 ± 4.2 | 40.0 ± 3.7 |
| Mixed | uuvc | 59.0 ± 3.7 | 45.3 ± 6.6 | 18.0 ± 11.3 | 11.0 ± 7.3 | 94.5 ± 2.5 | 68.8 ± 3.7 | 34.4 ± 4.6 |
| Mixed | vevo2_vc | 73.6 ± 5.2 | 73.4 ± 5.2 | 71.3 ± 6.0 | 77.4 ± 7.8 | 70.7 ± 4.4 | 78.1 ± 3.7 | 27.8 ± 5.1 |

Per segment:

| Task | Test set | Accuracy | Macro-F1 | PD F1 | Sensitivity | Specificity | AUC | EER |
|---|---|---|---|---|---|---|---|---|
| Mixed | original | 83.2 ± 3.3 | 81.9 ± 3.7 | 77.1 ± 5.0 | 72.0 ± 6.3 | 90.5 ± 2.1 | 89.1 ± 2.7 | 16.2 ± 3.1 |
| Mixed | knnvc | 75.9 ± 2.2 | 74.3 ± 2.6 | 68.0 ± 3.6 | 65.1 ± 5.4 | 82.9 ± 1.7 | 82.0 ± 2.8 | 24.4 ± 2.9 |
| Mixed | cosyvoice_vc | 80.0 ± 2.1 | 78.7 ± 2.2 | 73.6 ± 2.6 | 70.7 ± 2.8 | 86.1 ± 2.6 | 85.2 ± 2.5 | 21.2 ± 2.7 |
| Mixed | r_vc | 59.6 ± 3.6 | 59.5 ± 3.6 | 57.7 ± 3.5 | 69.8 ± 4.9 | 52.9 ± 5.0 | 69.0 ± 4.3 | 37.8 ± 3.4 |
| Mixed | uuvc | 61.5 ± 2.4 | 46.9 ± 3.6 | 19.0 ± 5.8 | 11.5 ± 3.7 | 94.0 ± 2.3 | 69.7 ± 3.4 | 34.6 ± 1.9 |
| Mixed | vevo2_vc | 70.4 ± 2.8 | 69.9 ± 2.8 | 66.0 ± 3.3 | 73.0 ± 4.3 | 68.7 ± 2.3 | 75.9 ± 3.0 | 29.4 ± 2.9 |
