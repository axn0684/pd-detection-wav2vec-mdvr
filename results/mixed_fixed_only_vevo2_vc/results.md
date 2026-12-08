Trained on `features_vevo2_vc`; fixed split, tested on the val speakers. Logistic regression, metrics in %.

Per recording:

| Task | Test set | Accuracy | Macro-F1 | PD F1 | Sensitivity | Specificity | AUC | EER |
|---|---|---|---|---|---|---|---|---|
| Mixed | original | 75.0 | 74.3 | 70.0 | 70.0 | 78.6 | 77.9 | 21.4 |
| Mixed | knnvc | 62.5 | 52.5 | 30.8 | 20.0 | 92.9 | 81.4 | 20.0 |
| Mixed | cosyvoice_vc | 58.3 | 55.6 | 44.4 | 40.0 | 71.4 | 72.1 | 28.6 |
| Mixed | r_vc | 50.0 | 39.5 | 14.3 | 10.0 | 78.6 | 61.4 | 42.9 |
| Mixed | uuvc | 54.2 | 35.1 | 0.0 | 0.0 | 92.9 | 68.6 | 40.0 |
| Mixed | vevo2_vc | 87.5 | 87.5 | 87.0 | 100.0 | 78.6 | 91.4 | 20.0 |

Per segment:

| Task | Test set | Accuracy | Macro-F1 | PD F1 | Sensitivity | Specificity | AUC | EER |
|---|---|---|---|---|---|---|---|---|
| Mixed | original | 78.5 | 77.3 | 72.1 | 68.8 | 85.1 | 80.4 | 22.3 |
| Mixed | knnvc | 70.9 | 62.7 | 45.2 | 29.7 | 98.9 | 85.9 | 20.3 |
| Mixed | cosyvoice_vc | 66.5 | 62.9 | 51.4 | 43.8 | 81.9 | 74.7 | 34.0 |
| Mixed | r_vc | 51.3 | 42.1 | 18.9 | 14.1 | 76.6 | 62.6 | 42.6 |
| Mixed | uuvc | 61.4 | 43.4 | 11.6 | 6.2 | 98.9 | 65.2 | 42.2 |
| Mixed | vevo2_vc | 81.6 | 81.4 | 79.1 | 85.9 | 78.7 | 91.1 | 18.8 |
