Trained on `features_r_vc`; fixed split, tested on the val speakers. Logistic regression, metrics in %.

Per recording:

| Task | Test set | Accuracy | Macro-F1 | PD F1 | Sensitivity | Specificity | AUC | EER |
|---|---|---|---|---|---|---|---|---|
| Mixed | original | 70.8 | 69.5 | 63.2 | 60.0 | 78.6 | 73.6 | 35.7 |
| Mixed | knnvc | 75.0 | 71.9 | 62.5 | 50.0 | 92.9 | 90.7 | 14.3 |
| Mixed | cosyvoice_vc | 70.8 | 69.5 | 63.2 | 60.0 | 78.6 | 80.0 | 21.4 |
| Mixed | r_vc | 70.8 | 68.1 | 58.8 | 50.0 | 85.7 | 79.3 | 28.6 |
| Mixed | uuvc | 54.2 | 35.1 | 0.0 | 0.0 | 92.9 | 62.9 | 40.0 |
| Mixed | vevo2_vc | 91.7 | 91.6 | 90.9 | 100.0 | 85.7 | 87.9 | 14.3 |

Per segment:

| Task | Test set | Accuracy | Macro-F1 | PD F1 | Sensitivity | Specificity | AUC | EER |
|---|---|---|---|---|---|---|---|---|
| Mixed | original | 74.1 | 72.4 | 65.5 | 60.9 | 83.0 | 75.0 | 31.2 |
| Mixed | knnvc | 75.3 | 71.0 | 59.8 | 45.3 | 95.7 | 89.5 | 18.1 |
| Mixed | cosyvoice_vc | 71.5 | 70.0 | 63.4 | 60.9 | 78.7 | 78.2 | 29.7 |
| Mixed | r_vc | 65.8 | 62.9 | 52.6 | 46.9 | 78.7 | 73.1 | 28.7 |
| Mixed | uuvc | 58.9 | 37.1 | 0.0 | 0.0 | 98.9 | 60.3 | 41.5 |
| Mixed | vevo2_vc | 75.3 | 75.0 | 72.3 | 79.7 | 72.3 | 81.3 | 24.5 |
