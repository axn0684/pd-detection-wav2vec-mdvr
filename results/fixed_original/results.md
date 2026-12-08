Trained on `features`; fixed split, tested on the val speakers. Logistic regression, metrics in %.

Per recording:

| Task | Test set | Accuracy | Macro-F1 | PD F1 | Sensitivity | Specificity | AUC | EER |
|---|---|---|---|---|---|---|---|---|
| ReadText | original | 91.7 | 91.6 | 90.9 | 100.0 | 85.7 | 97.1 | 14.3 |
| ReadText | knnvc | 66.7 | 65.7 | 71.4 | 100.0 | 42.9 | 82.9 | 20.0 |
| ReadText | cosyvoice_vc | 83.3 | 83.3 | 83.3 | 100.0 | 71.4 | 88.6 | 14.3 |
| ReadText | r_vc | 50.0 | 43.8 | 62.5 | 100.0 | 14.3 | 77.1 | 28.6 |
| ReadText | uuvc | 66.7 | 66.7 | 66.7 | 80.0 | 57.1 | 80.0 | 20.0 |
| ReadText | vevo2_vc | 50.0 | 43.8 | 62.5 | 100.0 | 14.3 | 85.7 | 14.3 |
| SpontaneousDialogue | original | 83.3 | 83.3 | 83.3 | 100.0 | 71.4 | 88.6 | 28.6 |
| SpontaneousDialogue | knnvc | 75.0 | 74.8 | 76.9 | 100.0 | 57.1 | 85.7 | 14.3 |
| SpontaneousDialogue | cosyvoice_vc | 75.0 | 74.8 | 76.9 | 100.0 | 57.1 | 88.6 | 14.3 |
| SpontaneousDialogue | r_vc | 66.7 | 65.7 | 71.4 | 100.0 | 42.9 | 65.7 | 40.0 |
| SpontaneousDialogue | uuvc | 75.0 | 74.8 | 76.9 | 100.0 | 57.1 | 74.3 | 28.6 |
| SpontaneousDialogue | vevo2_vc | 83.3 | 83.3 | 83.3 | 100.0 | 71.4 | 82.9 | 20.0 |

Per segment:

| Task | Test set | Accuracy | Macro-F1 | PD F1 | Sensitivity | Specificity | AUC | EER |
|---|---|---|---|---|---|---|---|---|
| ReadText | original | 90.6 | 89.8 | 87.1 | 90.0 | 90.9 | 96.6 | 10.0 |
| ReadText | knnvc | 63.5 | 63.4 | 65.2 | 96.7 | 45.5 | 84.8 | 20.0 |
| ReadText | cosyvoice_vc | 78.8 | 78.7 | 76.9 | 100.0 | 67.3 | 92.8 | 12.7 |
| ReadText | r_vc | 52.9 | 51.4 | 60.0 | 100.0 | 27.3 | 81.8 | 27.3 |
| ReadText | uuvc | 70.6 | 70.4 | 68.4 | 90.0 | 60.0 | 84.2 | 13.3 |
| ReadText | vevo2_vc | 48.2 | 45.5 | 57.7 | 100.0 | 20.0 | 91.6 | 16.4 |
| SpontaneousDialogue | original | 83.6 | 83.5 | 82.9 | 85.3 | 82.1 | 91.8 | 17.6 |
| SpontaneousDialogue | knnvc | 82.2 | 82.0 | 84.0 | 100.0 | 66.7 | 94.1 | 7.7 |
| SpontaneousDialogue | cosyvoice_vc | 84.9 | 84.8 | 86.1 | 100.0 | 71.8 | 95.8 | 8.8 |
| SpontaneousDialogue | r_vc | 69.9 | 68.9 | 74.4 | 94.1 | 48.7 | 82.0 | 26.5 |
| SpontaneousDialogue | uuvc | 78.1 | 77.6 | 81.0 | 100.0 | 59.0 | 84.7 | 20.5 |
| SpontaneousDialogue | vevo2_vc | 80.8 | 80.6 | 82.5 | 97.1 | 66.7 | 93.4 | 10.3 |
