Trained on `features` + `features_vevo2_vc` (augmentation); fixed split, tested on the val speakers. Logistic regression, metrics in %.

Per recording:

| Task | Test set | Accuracy | Macro-F1 | PD F1 | Sensitivity | Specificity | AUC | EER |
|---|---|---|---|---|---|---|---|---|
| ReadText | original | 83.3 | 82.9 | 80.0 | 80.0 | 85.7 | 88.6 | 20.0 |
| ReadText | knnvc | 66.7 | 62.5 | 50.0 | 40.0 | 85.7 | 85.7 | 14.3 |
| ReadText | cosyvoice_vc | 83.3 | 81.2 | 75.0 | 60.0 | 100.0 | 97.1 | 14.3 |
| ReadText | r_vc | 50.0 | 43.8 | 25.0 | 20.0 | 71.4 | 74.3 | 28.6 |
| ReadText | uuvc | 58.3 | 36.8 | 0.0 | 0.0 | 100.0 | 62.9 | 40.0 |
| ReadText | vevo2_vc | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 0.0 |
| SpontaneousDialogue | original | 75.0 | 74.8 | 76.9 | 100.0 | 57.1 | 88.6 | 14.3 |
| SpontaneousDialogue | knnvc | 91.7 | 91.6 | 90.9 | 100.0 | 85.7 | 85.7 | 14.3 |
| SpontaneousDialogue | cosyvoice_vc | 83.3 | 83.3 | 83.3 | 100.0 | 71.4 | 94.3 | 14.3 |
| SpontaneousDialogue | r_vc | 66.7 | 66.7 | 66.7 | 80.0 | 57.1 | 71.4 | 28.6 |
| SpontaneousDialogue | uuvc | 83.3 | 83.3 | 83.3 | 100.0 | 71.4 | 77.1 | 28.6 |
| SpontaneousDialogue | vevo2_vc | 83.3 | 83.3 | 83.3 | 100.0 | 71.4 | 88.6 | 28.6 |

Per segment:

| Task | Test set | Accuracy | Macro-F1 | PD F1 | Sensitivity | Specificity | AUC | EER |
|---|---|---|---|---|---|---|---|---|
| ReadText | original | 85.9 | 84.8 | 80.6 | 83.3 | 87.3 | 89.9 | 16.7 |
| ReadText | knnvc | 75.3 | 68.3 | 53.3 | 40.0 | 94.5 | 91.3 | 12.7 |
| ReadText | cosyvoice_vc | 80.0 | 74.3 | 62.2 | 46.7 | 98.2 | 92.1 | 20.0 |
| ReadText | r_vc | 57.6 | 47.7 | 25.0 | 20.0 | 78.2 | 69.6 | 32.7 |
| ReadText | uuvc | 63.5 | 38.8 | 0.0 | 0.0 | 98.2 | 64.4 | 40.0 |
| ReadText | vevo2_vc | 88.2 | 87.6 | 84.8 | 93.3 | 85.5 | 95.5 | 9.1 |
| SpontaneousDialogue | original | 84.9 | 84.9 | 85.7 | 97.1 | 74.4 | 92.1 | 15.4 |
| SpontaneousDialogue | knnvc | 94.5 | 94.5 | 94.3 | 97.1 | 92.3 | 97.1 | 5.1 |
| SpontaneousDialogue | cosyvoice_vc | 89.0 | 89.0 | 89.2 | 97.1 | 82.1 | 95.8 | 12.8 |
| SpontaneousDialogue | r_vc | 72.6 | 72.5 | 74.4 | 85.3 | 61.5 | 73.5 | 33.3 |
| SpontaneousDialogue | uuvc | 79.5 | 79.4 | 80.5 | 91.2 | 69.2 | 87.1 | 20.5 |
| SpontaneousDialogue | vevo2_vc | 79.5 | 79.3 | 81.0 | 94.1 | 66.7 | 90.0 | 26.5 |
