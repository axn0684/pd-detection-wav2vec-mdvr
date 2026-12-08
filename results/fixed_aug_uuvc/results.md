Trained on `features` + `features_uuvc` (augmentation); fixed split, tested on the val speakers. Logistic regression, metrics in %.

Per recording:

| Task | Test set | Accuracy | Macro-F1 | PD F1 | Sensitivity | Specificity | AUC | EER |
|---|---|---|---|---|---|---|---|---|
| ReadText | original | 83.3 | 82.9 | 80.0 | 80.0 | 85.7 | 85.7 | 20.0 |
| ReadText | knnvc | 83.3 | 82.9 | 80.0 | 80.0 | 85.7 | 80.0 | 20.0 |
| ReadText | cosyvoice_vc | 75.0 | 73.3 | 66.7 | 60.0 | 85.7 | 91.4 | 14.3 |
| ReadText | r_vc | 75.0 | 74.8 | 76.9 | 100.0 | 57.1 | 74.3 | 28.6 |
| ReadText | uuvc | 66.7 | 55.6 | 33.3 | 20.0 | 100.0 | 82.9 | 28.6 |
| ReadText | vevo2_vc | 75.0 | 74.8 | 76.9 | 100.0 | 57.1 | 100.0 | 0.0 |
| SpontaneousDialogue | original | 75.0 | 74.8 | 72.7 | 80.0 | 71.4 | 82.9 | 28.6 |
| SpontaneousDialogue | knnvc | 83.3 | 83.3 | 83.3 | 100.0 | 71.4 | 88.6 | 14.3 |
| SpontaneousDialogue | cosyvoice_vc | 91.7 | 91.6 | 90.9 | 100.0 | 85.7 | 88.6 | 14.3 |
| SpontaneousDialogue | r_vc | 66.7 | 66.7 | 66.7 | 80.0 | 57.1 | 74.3 | 28.6 |
| SpontaneousDialogue | uuvc | 75.0 | 74.8 | 72.7 | 80.0 | 71.4 | 80.0 | 20.0 |
| SpontaneousDialogue | vevo2_vc | 83.3 | 82.9 | 80.0 | 80.0 | 85.7 | 91.4 | 14.3 |

Per segment:

| Task | Test set | Accuracy | Macro-F1 | PD F1 | Sensitivity | Specificity | AUC | EER |
|---|---|---|---|---|---|---|---|---|
| ReadText | original | 80.0 | 77.2 | 69.1 | 63.3 | 89.1 | 84.3 | 23.3 |
| ReadText | knnvc | 85.9 | 84.0 | 78.6 | 73.3 | 92.7 | 87.9 | 18.2 |
| ReadText | cosyvoice_vc | 81.2 | 78.3 | 70.4 | 63.3 | 90.9 | 89.3 | 16.7 |
| ReadText | r_vc | 69.4 | 69.4 | 69.0 | 96.7 | 54.5 | 78.1 | 27.3 |
| ReadText | uuvc | 76.5 | 69.3 | 54.5 | 40.0 | 96.4 | 78.6 | 34.5 |
| ReadText | vevo2_vc | 69.4 | 69.4 | 69.0 | 96.7 | 54.5 | 93.4 | 16.4 |
| SpontaneousDialogue | original | 79.5 | 79.4 | 78.3 | 79.4 | 79.5 | 87.9 | 20.5 |
| SpontaneousDialogue | knnvc | 90.4 | 90.4 | 89.9 | 91.2 | 89.7 | 96.2 | 8.8 |
| SpontaneousDialogue | cosyvoice_vc | 89.0 | 88.9 | 87.9 | 85.3 | 92.3 | 97.2 | 8.8 |
| SpontaneousDialogue | r_vc | 68.5 | 68.3 | 70.9 | 82.4 | 56.4 | 80.4 | 26.5 |
| SpontaneousDialogue | uuvc | 79.5 | 79.1 | 76.2 | 70.6 | 87.2 | 89.4 | 20.6 |
| SpontaneousDialogue | vevo2_vc | 87.7 | 87.6 | 86.6 | 85.3 | 89.7 | 95.2 | 12.8 |
