Trained on `features` + `features_r_vc` (augmentation); fixed split, tested on the val speakers. Logistic regression, metrics in %.

Per recording:

| Task | Test set | Accuracy | Macro-F1 | PD F1 | Sensitivity | Specificity | AUC | EER |
|---|---|---|---|---|---|---|---|---|
| ReadText | original | 83.3 | 82.9 | 80.0 | 80.0 | 85.7 | 88.6 | 14.3 |
| ReadText | knnvc | 75.0 | 69.7 | 57.1 | 40.0 | 100.0 | 97.1 | 14.3 |
| ReadText | cosyvoice_vc | 83.3 | 81.2 | 75.0 | 60.0 | 100.0 | 94.3 | 20.0 |
| ReadText | r_vc | 75.0 | 73.3 | 66.7 | 60.0 | 85.7 | 77.1 | 20.0 |
| ReadText | uuvc | 58.3 | 36.8 | 0.0 | 0.0 | 100.0 | 68.6 | 28.6 |
| ReadText | vevo2_vc | 91.7 | 91.6 | 90.9 | 100.0 | 85.7 | 94.3 | 14.3 |
| SpontaneousDialogue | original | 83.3 | 83.3 | 83.3 | 100.0 | 71.4 | 80.0 | 28.6 |
| SpontaneousDialogue | knnvc | 91.7 | 91.6 | 90.9 | 100.0 | 85.7 | 94.3 | 14.3 |
| SpontaneousDialogue | cosyvoice_vc | 83.3 | 82.9 | 80.0 | 80.0 | 85.7 | 94.3 | 14.3 |
| SpontaneousDialogue | r_vc | 83.3 | 82.9 | 80.0 | 80.0 | 85.7 | 85.7 | 20.0 |
| SpontaneousDialogue | uuvc | 50.0 | 33.3 | 0.0 | 0.0 | 85.7 | 74.3 | 28.6 |
| SpontaneousDialogue | vevo2_vc | 83.3 | 82.9 | 80.0 | 80.0 | 85.7 | 88.6 | 14.3 |

Per segment:

| Task | Test set | Accuracy | Macro-F1 | PD F1 | Sensitivity | Specificity | AUC | EER |
|---|---|---|---|---|---|---|---|---|
| ReadText | original | 87.1 | 85.7 | 81.4 | 80.0 | 90.9 | 92.5 | 14.5 |
| ReadText | knnvc | 84.7 | 80.9 | 72.3 | 56.7 | 100.0 | 95.3 | 13.3 |
| ReadText | cosyvoice_vc | 83.5 | 80.2 | 72.0 | 60.0 | 96.4 | 91.2 | 16.7 |
| ReadText | r_vc | 70.6 | 65.7 | 52.8 | 46.7 | 83.6 | 79.3 | 23.6 |
| ReadText | uuvc | 64.7 | 39.3 | 0.0 | 0.0 | 100.0 | 69.0 | 36.4 |
| ReadText | vevo2_vc | 80.0 | 79.6 | 76.7 | 93.3 | 72.7 | 88.2 | 20.0 |
| SpontaneousDialogue | original | 86.3 | 86.3 | 86.5 | 94.1 | 79.5 | 90.6 | 20.5 |
| SpontaneousDialogue | knnvc | 95.9 | 95.9 | 95.5 | 94.1 | 97.4 | 98.4 | 5.1 |
| SpontaneousDialogue | cosyvoice_vc | 84.9 | 84.8 | 83.6 | 82.4 | 87.2 | 95.3 | 14.7 |
| SpontaneousDialogue | r_vc | 75.3 | 75.1 | 72.7 | 70.6 | 79.5 | 81.0 | 23.1 |
| SpontaneousDialogue | uuvc | 52.1 | 36.6 | 5.4 | 2.9 | 94.9 | 78.7 | 23.5 |
| SpontaneousDialogue | vevo2_vc | 76.7 | 76.6 | 75.4 | 76.5 | 76.9 | 86.0 | 23.5 |
