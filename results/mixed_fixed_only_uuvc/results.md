Trained on `features_uuvc`; fixed split, tested on the val speakers. Logistic regression, metrics in %.

Per recording:

| Task | Test set | Accuracy | Macro-F1 | PD F1 | Sensitivity | Specificity | AUC | EER |
|---|---|---|---|---|---|---|---|---|
| Mixed | original | 66.7 | 62.5 | 50.0 | 40.0 | 85.7 | 62.9 | 40.0 |
| Mixed | knnvc | 70.8 | 66.1 | 53.3 | 40.0 | 92.9 | 80.7 | 20.0 |
| Mixed | cosyvoice_vc | 66.7 | 55.6 | 33.3 | 20.0 | 100.0 | 68.6 | 40.0 |
| Mixed | r_vc | 70.8 | 69.5 | 63.2 | 60.0 | 78.6 | 72.1 | 28.6 |
| Mixed | uuvc | 66.7 | 62.5 | 50.0 | 40.0 | 85.7 | 74.3 | 35.7 |
| Mixed | vevo2_vc | 75.0 | 71.9 | 62.5 | 50.0 | 92.9 | 86.4 | 21.4 |

Per segment:

| Task | Test set | Accuracy | Macro-F1 | PD F1 | Sensitivity | Specificity | AUC | EER |
|---|---|---|---|---|---|---|---|---|
| Mixed | original | 67.1 | 62.0 | 48.0 | 37.5 | 87.2 | 60.3 | 41.5 |
| Mixed | knnvc | 71.5 | 65.3 | 50.5 | 35.9 | 95.7 | 83.5 | 20.3 |
| Mixed | cosyvoice_vc | 66.5 | 58.0 | 39.1 | 26.6 | 93.6 | 70.5 | 36.2 |
| Mixed | r_vc | 67.7 | 67.3 | 63.8 | 70.3 | 66.0 | 66.8 | 33.0 |
| Mixed | uuvc | 69.0 | 65.1 | 53.3 | 43.8 | 86.2 | 72.7 | 34.4 |
| Mixed | vevo2_vc | 70.3 | 66.8 | 56.1 | 46.9 | 86.2 | 79.7 | 28.7 |
