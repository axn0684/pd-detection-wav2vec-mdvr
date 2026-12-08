Trained on `features` + `features_cosyvoice_vc` (augmentation); fixed split, tested on the val speakers. Logistic regression, metrics in %.

Per recording:

| Task | Test set | Accuracy | Macro-F1 | PD F1 | Sensitivity | Specificity | AUC | EER |
|---|---|---|---|---|---|---|---|---|
| Mixed | original | 87.5 | 87.5 | 87.0 | 100.0 | 78.6 | 87.9 | 21.4 |
| Mixed | knnvc | 87.5 | 87.3 | 85.7 | 90.0 | 85.7 | 92.1 | 14.3 |
| Mixed | cosyvoice_vc | 91.7 | 91.6 | 90.9 | 100.0 | 85.7 | 99.3 | 7.1 |
| Mixed | r_vc | 70.8 | 70.8 | 72.0 | 90.0 | 57.1 | 72.1 | 35.7 |
| Mixed | uuvc | 62.5 | 59.0 | 47.1 | 40.0 | 78.6 | 72.1 | 35.7 |
| Mixed | vevo2_vc | 83.3 | 83.3 | 83.3 | 100.0 | 71.4 | 92.9 | 21.4 |

Per segment:

| Task | Test set | Accuracy | Macro-F1 | PD F1 | Sensitivity | Specificity | AUC | EER |
|---|---|---|---|---|---|---|---|---|
| Mixed | original | 88.6 | 88.3 | 86.4 | 89.1 | 88.3 | 94.2 | 11.7 |
| Mixed | knnvc | 93.0 | 92.8 | 91.3 | 90.6 | 94.7 | 96.2 | 5.3 |
| Mixed | cosyvoice_vc | 88.0 | 87.9 | 86.9 | 98.4 | 80.9 | 97.8 | 10.6 |
| Mixed | r_vc | 70.3 | 70.2 | 69.3 | 82.8 | 61.7 | 76.1 | 31.2 |
| Mixed | uuvc | 63.3 | 55.5 | 37.0 | 26.6 | 88.3 | 79.8 | 25.5 |
| Mixed | vevo2_vc | 79.1 | 79.1 | 79.0 | 96.9 | 67.0 | 91.3 | 19.1 |
