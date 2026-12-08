Trained on `features` + `features_cosyvoice_vc` (augmentation); fixed split, tested on the val speakers. Logistic regression, metrics in %.

Per recording:

| Task | Test set | Accuracy | Macro-F1 | PD F1 | Sensitivity | Specificity | AUC | EER |
|---|---|---|---|---|---|---|---|---|
| ReadText | original | 83.3 | 82.9 | 80.0 | 80.0 | 85.7 | 94.3 | 14.3 |
| ReadText | knnvc | 83.3 | 81.2 | 75.0 | 60.0 | 100.0 | 97.1 | 14.3 |
| ReadText | cosyvoice_vc | 91.7 | 91.6 | 90.9 | 100.0 | 85.7 | 100.0 | 0.0 |
| ReadText | r_vc | 75.0 | 74.8 | 76.9 | 100.0 | 57.1 | 74.3 | 28.6 |
| ReadText | uuvc | 58.3 | 36.8 | 0.0 | 0.0 | 100.0 | 74.3 | 28.6 |
| ReadText | vevo2_vc | 66.7 | 65.7 | 71.4 | 100.0 | 42.9 | 91.4 | 14.3 |
| SpontaneousDialogue | original | 66.7 | 66.7 | 66.7 | 80.0 | 57.1 | 77.1 | 28.6 |
| SpontaneousDialogue | knnvc | 83.3 | 83.3 | 83.3 | 100.0 | 71.4 | 85.7 | 14.3 |
| SpontaneousDialogue | cosyvoice_vc | 75.0 | 74.8 | 76.9 | 100.0 | 57.1 | 100.0 | 0.0 |
| SpontaneousDialogue | r_vc | 58.3 | 58.0 | 61.5 | 80.0 | 42.9 | 68.6 | 42.9 |
| SpontaneousDialogue | uuvc | 66.7 | 66.7 | 66.7 | 80.0 | 57.1 | 65.7 | 42.9 |
| SpontaneousDialogue | vevo2_vc | 75.0 | 74.8 | 72.7 | 80.0 | 71.4 | 88.6 | 20.0 |

Per segment:

| Task | Test set | Accuracy | Macro-F1 | PD F1 | Sensitivity | Specificity | AUC | EER |
|---|---|---|---|---|---|---|---|---|
| ReadText | original | 83.5 | 81.4 | 75.0 | 70.0 | 90.9 | 91.8 | 16.4 |
| ReadText | knnvc | 89.4 | 87.7 | 83.0 | 73.3 | 98.2 | 96.1 | 10.0 |
| ReadText | cosyvoice_vc | 89.4 | 89.0 | 87.0 | 100.0 | 83.6 | 97.7 | 10.0 |
| ReadText | r_vc | 74.1 | 73.8 | 71.1 | 90.0 | 65.5 | 78.7 | 30.0 |
| ReadText | uuvc | 64.7 | 39.3 | 0.0 | 0.0 | 100.0 | 76.2 | 26.7 |
| ReadText | vevo2_vc | 64.7 | 64.6 | 66.7 | 100.0 | 45.5 | 87.6 | 20.0 |
| SpontaneousDialogue | original | 78.1 | 78.1 | 77.8 | 82.4 | 74.4 | 86.4 | 25.6 |
| SpontaneousDialogue | knnvc | 91.8 | 91.8 | 91.7 | 97.1 | 87.2 | 96.8 | 10.3 |
| SpontaneousDialogue | cosyvoice_vc | 84.9 | 84.9 | 85.7 | 97.1 | 74.4 | 98.5 | 5.9 |
| SpontaneousDialogue | r_vc | 64.4 | 64.2 | 66.7 | 76.5 | 53.8 | 73.2 | 38.2 |
| SpontaneousDialogue | uuvc | 68.5 | 68.1 | 64.6 | 61.8 | 74.4 | 79.5 | 25.6 |
| SpontaneousDialogue | vevo2_vc | 75.3 | 75.3 | 76.3 | 85.3 | 66.7 | 87.2 | 23.1 |
