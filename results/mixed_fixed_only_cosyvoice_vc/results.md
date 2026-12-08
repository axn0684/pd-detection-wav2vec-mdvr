Trained on `features_cosyvoice_vc`; fixed split, tested on the val speakers. Logistic regression, metrics in %.

Per recording:

| Task | Test set | Accuracy | Macro-F1 | PD F1 | Sensitivity | Specificity | AUC | EER |
|---|---|---|---|---|---|---|---|---|
| Mixed | original | 70.8 | 70.4 | 66.7 | 70.0 | 71.4 | 80.7 | 28.6 |
| Mixed | knnvc | 70.8 | 66.1 | 53.3 | 40.0 | 92.9 | 89.3 | 14.3 |
| Mixed | cosyvoice_vc | 79.2 | 78.8 | 76.2 | 80.0 | 78.6 | 92.9 | 20.0 |
| Mixed | r_vc | 62.5 | 59.0 | 47.1 | 40.0 | 78.6 | 76.4 | 28.6 |
| Mixed | uuvc | 54.2 | 35.1 | 0.0 | 0.0 | 92.9 | 67.1 | 35.7 |
| Mixed | vevo2_vc | 79.2 | 78.8 | 76.2 | 80.0 | 78.6 | 85.7 | 20.0 |

Per segment:

| Task | Test set | Accuracy | Macro-F1 | PD F1 | Sensitivity | Specificity | AUC | EER |
|---|---|---|---|---|---|---|---|---|
| Mixed | original | 68.4 | 67.7 | 63.2 | 67.2 | 69.1 | 78.5 | 30.9 |
| Mixed | knnvc | 80.4 | 77.2 | 68.7 | 53.1 | 98.9 | 93.7 | 10.9 |
| Mixed | cosyvoice_vc | 81.6 | 81.4 | 79.1 | 85.9 | 78.7 | 88.8 | 19.1 |
| Mixed | r_vc | 67.1 | 64.6 | 55.2 | 50.0 | 78.7 | 75.5 | 25.0 |
| Mixed | uuvc | 58.9 | 37.1 | 0.0 | 0.0 | 98.9 | 68.3 | 38.3 |
| Mixed | vevo2_vc | 74.7 | 74.1 | 70.1 | 73.4 | 75.5 | 82.9 | 25.5 |
