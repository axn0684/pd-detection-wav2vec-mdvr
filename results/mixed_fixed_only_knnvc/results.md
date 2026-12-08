Trained on `features_knnvc`; fixed split, tested on the val speakers. Logistic regression, metrics in %.

Per recording:

| Task | Test set | Accuracy | Macro-F1 | PD F1 | Sensitivity | Specificity | AUC | EER |
|---|---|---|---|---|---|---|---|---|
| Mixed | original | 70.8 | 69.5 | 63.2 | 60.0 | 78.6 | 77.1 | 30.0 |
| Mixed | knnvc | 87.5 | 86.9 | 84.2 | 80.0 | 92.9 | 90.7 | 14.3 |
| Mixed | cosyvoice_vc | 83.3 | 82.9 | 80.0 | 80.0 | 85.7 | 87.1 | 20.0 |
| Mixed | r_vc | 66.7 | 65.7 | 60.0 | 60.0 | 71.4 | 66.4 | 30.0 |
| Mixed | uuvc | 54.2 | 35.1 | 0.0 | 0.0 | 92.9 | 61.4 | 40.0 |
| Mixed | vevo2_vc | 75.0 | 74.8 | 72.7 | 80.0 | 71.4 | 83.6 | 21.4 |

Per segment:

| Task | Test set | Accuracy | Macro-F1 | PD F1 | Sensitivity | Specificity | AUC | EER |
|---|---|---|---|---|---|---|---|---|
| Mixed | original | 71.5 | 68.8 | 59.5 | 51.6 | 85.1 | 81.4 | 27.7 |
| Mixed | knnvc | 85.4 | 84.5 | 80.7 | 75.0 | 92.6 | 92.5 | 14.9 |
| Mixed | cosyvoice_vc | 78.5 | 77.6 | 73.0 | 71.9 | 83.0 | 85.2 | 20.2 |
| Mixed | r_vc | 67.7 | 66.6 | 60.5 | 60.9 | 72.3 | 70.4 | 28.7 |
| Mixed | uuvc | 58.9 | 37.1 | 0.0 | 0.0 | 98.9 | 63.6 | 42.2 |
| Mixed | vevo2_vc | 71.5 | 71.1 | 67.6 | 73.4 | 70.2 | 77.9 | 28.1 |
