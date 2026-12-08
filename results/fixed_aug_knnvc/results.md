Trained on `features` + `features_knnvc` (augmentation); fixed split, tested on the val speakers. Logistic regression, metrics in %.

Per recording:

| Task | Test set | Accuracy | Macro-F1 | PD F1 | Sensitivity | Specificity | AUC | EER |
|---|---|---|---|---|---|---|---|---|
| ReadText | original | 83.3 | 82.9 | 80.0 | 80.0 | 85.7 | 88.6 | 20.0 |
| ReadText | knnvc | 83.3 | 82.9 | 80.0 | 80.0 | 85.7 | 94.3 | 14.3 |
| ReadText | cosyvoice_vc | 91.7 | 91.6 | 90.9 | 100.0 | 85.7 | 100.0 | 0.0 |
| ReadText | r_vc | 75.0 | 74.8 | 76.9 | 100.0 | 57.1 | 68.6 | 40.0 |
| ReadText | uuvc | 58.3 | 36.8 | 0.0 | 0.0 | 100.0 | 74.3 | 28.6 |
| ReadText | vevo2_vc | 66.7 | 65.7 | 71.4 | 100.0 | 42.9 | 100.0 | 0.0 |
| SpontaneousDialogue | original | 83.3 | 83.3 | 83.3 | 100.0 | 71.4 | 82.9 | 28.6 |
| SpontaneousDialogue | knnvc | 91.7 | 91.6 | 90.9 | 100.0 | 85.7 | 94.3 | 14.3 |
| SpontaneousDialogue | cosyvoice_vc | 83.3 | 83.3 | 83.3 | 100.0 | 71.4 | 85.7 | 14.3 |
| SpontaneousDialogue | r_vc | 66.7 | 65.7 | 60.0 | 60.0 | 71.4 | 65.7 | 28.6 |
| SpontaneousDialogue | uuvc | 66.7 | 62.5 | 50.0 | 40.0 | 85.7 | 77.1 | 28.6 |
| SpontaneousDialogue | vevo2_vc | 83.3 | 83.3 | 83.3 | 100.0 | 71.4 | 94.3 | 20.0 |

Per segment:

| Task | Test set | Accuracy | Macro-F1 | PD F1 | Sensitivity | Specificity | AUC | EER |
|---|---|---|---|---|---|---|---|---|
| ReadText | original | 81.2 | 79.1 | 72.4 | 70.0 | 87.3 | 91.6 | 14.5 |
| ReadText | knnvc | 83.5 | 82.0 | 76.7 | 76.7 | 87.3 | 92.3 | 16.7 |
| ReadText | cosyvoice_vc | 89.4 | 88.3 | 84.7 | 83.3 | 92.7 | 96.4 | 12.7 |
| ReadText | r_vc | 69.4 | 69.2 | 66.7 | 86.7 | 60.0 | 75.2 | 30.9 |
| ReadText | uuvc | 63.5 | 38.8 | 0.0 | 0.0 | 98.2 | 74.2 | 27.3 |
| ReadText | vevo2_vc | 63.5 | 63.3 | 65.9 | 100.0 | 43.6 | 91.8 | 16.7 |
| SpontaneousDialogue | original | 83.6 | 83.5 | 84.2 | 94.1 | 74.4 | 87.0 | 23.1 |
| SpontaneousDialogue | knnvc | 93.2 | 93.1 | 92.8 | 94.1 | 92.3 | 97.7 | 5.9 |
| SpontaneousDialogue | cosyvoice_vc | 83.6 | 83.5 | 84.2 | 94.1 | 74.4 | 94.3 | 10.3 |
| SpontaneousDialogue | r_vc | 67.1 | 67.0 | 64.7 | 64.7 | 69.2 | 71.3 | 32.4 |
| SpontaneousDialogue | uuvc | 54.8 | 42.3 | 15.4 | 8.8 | 94.9 | 81.9 | 23.1 |
| SpontaneousDialogue | vevo2_vc | 79.5 | 79.4 | 78.9 | 82.4 | 76.9 | 87.9 | 20.6 |
