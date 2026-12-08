Trained on `features`; fixed split, tested on the val speakers. Logistic regression, metrics in %.

Per recording:

| Task | Test set | Accuracy | Macro-F1 | PD F1 | Sensitivity | Specificity | AUC | EER |
|---|---|---|---|---|---|---|---|---|
| Mixed | original | 87.5 | 87.5 | 87.0 | 100.0 | 78.6 | 93.6 | 20.0 |
| Mixed | knnvc | 75.0 | 74.8 | 76.9 | 100.0 | 57.1 | 80.7 | 21.4 |
| Mixed | cosyvoice_vc | 79.2 | 79.1 | 80.0 | 100.0 | 64.3 | 86.4 | 21.4 |
| Mixed | r_vc | 58.3 | 55.6 | 66.7 | 100.0 | 28.6 | 77.9 | 30.0 |
| Mixed | uuvc | 66.7 | 65.7 | 71.4 | 100.0 | 42.9 | 80.7 | 28.6 |
| Mixed | vevo2_vc | 70.8 | 70.4 | 74.1 | 100.0 | 50.0 | 86.4 | 14.3 |

Per segment:

| Task | Test set | Accuracy | Macro-F1 | PD F1 | Sensitivity | Specificity | AUC | EER |
|---|---|---|---|---|---|---|---|---|
| Mixed | original | 89.2 | 89.1 | 87.8 | 95.3 | 85.1 | 95.9 | 9.6 |
| Mixed | knnvc | 74.7 | 74.6 | 75.9 | 98.4 | 58.5 | 90.2 | 12.8 |
| Mixed | cosyvoice_vc | 84.8 | 84.8 | 84.2 | 100.0 | 74.5 | 94.0 | 12.5 |
| Mixed | r_vc | 64.6 | 63.6 | 69.6 | 100.0 | 40.4 | 85.3 | 23.4 |
| Mixed | uuvc | 70.9 | 70.7 | 73.3 | 98.4 | 52.1 | 86.0 | 22.3 |
| Mixed | vevo2_vc | 65.2 | 64.4 | 69.6 | 98.4 | 42.6 | 92.7 | 11.7 |
