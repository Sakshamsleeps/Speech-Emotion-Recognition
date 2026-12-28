# Model Results

## Baseline: MFCC + Delta Summary Features + RBF SVM

- **Features:** 40 MFCCs + 40 first-order deltas (mean and std over time = 160 features)
- **Classifier:** `StandardScaler` + `SVC(kernel='rbf', class_weight='balanced', random_state=42)`
- **Train split:** 5982 clips across 81 actors
- **Validation split:** 1324 clips across 18 actors
- **Test split:** Untouched
- **Best hyperparameters (chosen on validation actors):** `C=10.0`, `gamma=0.001`
- **Validation Accuracy:** `0.4690` (46.90%)
- **Validation Macro-F1:** `0.4640`

### Top 5 Validation Grid Configurations

| C | gamma | Validation Accuracy | Validation Macro-F1 |
| ---: | --- | ---: | ---: |
| 10.0 | `0.001` | 0.4690 | 0.4640 |
| 30.0 | `0.001` | 0.4675 | 0.4627 |
| 3.0 | `scale` | 0.4645 | 0.4593 |
| 1.0 | `0.01` | 0.4622 | 0.4539 |
| 3.0 | `0.005` | 0.4592 | 0.4534 |

### Validation Per-Class Metrics

```text
              precision    recall  f1-score   support

       angry     0.5016    0.6930    0.5820       228
     disgust     0.4581    0.4079    0.4316       228
        fear     0.5704    0.3553    0.4378       228
       happy     0.4196    0.4123    0.4159       228
     neutral     0.3655    0.4946    0.4203       184
         sad     0.5445    0.4561    0.4964       228

    accuracy                         0.4690      1324
   macro avg     0.4766    0.4699    0.4640      1324
weighted avg     0.4803    0.4690    0.4655      1324
```

### Validation Confusion Matrix

| True \ Pred | angry | disgust | fear | happy | neutral | sad |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **angry** | 158 | 15 | 9 | 32 | 13 | 1 |
| **disgust** | 39 | 93 | 8 | 29 | 35 | 24 |
| **fear** | 40 | 18 | 81 | 30 | 24 | 35 |
| **happy** | 57 | 21 | 19 | 94 | 26 | 11 |
| **neutral** | 16 | 26 | 6 | 29 | 91 | 16 |
| **sad** | 5 | 30 | 19 | 10 | 60 | 104 |

## Final Test Set Evaluation (Run Once on Held-Out Test Actors)

- **Test split:** 1192 clips across 16 unseen actors (CREMA-D: 1060 clips / 13 actors, RAVDESS: 132 clips / 3 actors)
- **CNN checkpoint:** `models/cnn.pt` (best epoch `17`, val accuracy `0.5227`, val macro-F1 `0.5164`, parameters `389,862`)

### Overall Test Comparison

| Model | Test Accuracy | Test Macro-F1 |
| --- | ---: | ---: |
| Baseline (MFCC+Delta RBF SVM) | 0.5092 (50.92%) | 0.5053 |
| EmotionCNN (4-Block Log-Mel CNN) | 0.5218 (52.18%) | 0.5176 |

### Test Results per Dataset

| Model | Dataset | Clips | Actors | Accuracy | Macro-F1 |
| --- | --- | ---: | ---: | ---: | ---: |
| Baseline SVM | cremad | 1060 | 13 | 0.5179 (51.79%) | 0.5140 |
| Baseline SVM | ravdess | 132 | 3 | 0.4394 (43.94%) | 0.4135 |
| EmotionCNN | cremad | 1060 | 13 | 0.5387 (53.87%) | 0.5333 |
| EmotionCNN | ravdess | 132 | 3 | 0.3864 (38.64%) | 0.3747 |

### Baseline (MFCC+Delta RBF SVM) — Test Metrics

```text
              precision    recall  f1-score   support

       angry     0.6204    0.6537    0.6366       205
     disgust     0.4767    0.4000    0.4350       205
        fear     0.4765    0.3951    0.4320       205
       happy     0.5192    0.3951    0.4488       205
     neutral     0.4779    0.6467    0.5496       167
         sad     0.4802    0.5902    0.5295       205

    accuracy                         0.5092      1192
   macro avg     0.5085    0.5135    0.5053      1192
weighted avg     0.5095    0.5092    0.5038      1192
```

| True \ Pred | angry | disgust | fear | happy | neutral | sad |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **angry** | 134 | 25 | 12 | 24 | 6 | 4 |
| **disgust** | 22 | 82 | 13 | 16 | 38 | 34 |
| **fear** | 10 | 15 | 81 | 19 | 21 | 59 |
| **happy** | 39 | 20 | 29 | 81 | 27 | 9 |
| **neutral** | 5 | 7 | 9 | 13 | 108 | 25 |
| **sad** | 6 | 23 | 26 | 3 | 26 | 121 |

### EmotionCNN (4-Block Log-Mel CNN) — Test Metrics

```text
              precision    recall  f1-score   support

       angry     0.6884    0.6683    0.6782       205
     disgust     0.5538    0.5268    0.5400       205
        fear     0.4581    0.4000    0.4271       205
       happy     0.5593    0.3220    0.4087       205
     neutral     0.5333    0.5269    0.5301       167
         sad     0.4196    0.6878    0.5213       205

    accuracy                         0.5218      1192
   macro avg     0.5354    0.5220    0.5176      1192
weighted avg     0.5355    0.5218    0.5172      1192
```

| True \ Pred | angry | disgust | fear | happy | neutral | sad |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **angry** | 137 | 22 | 10 | 28 | 3 | 5 |
| **disgust** | 21 | 108 | 6 | 13 | 18 | 39 |
| **fear** | 12 | 9 | 82 | 7 | 17 | 78 |
| **happy** | 25 | 23 | 47 | 66 | 25 | 19 |
| **neutral** | 0 | 12 | 9 | 4 | 88 | 54 |
| **sad** | 4 | 21 | 25 | 0 | 14 | 141 |

### Top Observed Confusions (Test Set)

- **EmotionCNN top off-diagonal pairs:** `fear -> sad` (78), `neutral -> sad` (54), `happy -> fear` (47), `disgust -> sad` (39), `angry -> happy` (28)
- **Baseline SVM top off-diagonal pairs:** `fear -> sad` (59), `happy -> angry` (39), `disgust -> neutral` (38), `disgust -> sad` (34), `happy -> fear` (29)

### Why Certain Emotions Get Confused (Plain Words)

1. **`fear` and `neutral` getting predicted as `sad` (`fear -> sad`: 78, `neutral -> sad`: 54, `disgust -> sad`: 39):**
   - Low-energy emotions sound similar when you only look at audio tone without knowing the words.
   - `sad`, quiet `fear`, `neutral`, and restrained `disgust` all tend to have softer volume, slower pacing, and flatter pitch.
   - Because our preprocessing peak-normalises every clip to the same maximum loudness (`1.0`) and normalises each spectrogram individually, overall loudness differences are removed, making quiet `fear` or `neutral` clips look very close to `sad` (giving `sad` high recall `0.6878` but lower precision `0.4196`).
2. **`happy` getting confused with `fear` (`47`) and `angry` (`25`):**
   - `happy`, `angry`, and panicked `fear` are all **high-energy, high-arousal** emotions with higher pitch, faster changes, and brighter high-frequency energy.
   - Without text context (knowing *what* was said), excited laughter-like speech (`happy`) and tense/loud speech (`fear` or `angry`) overlap heavily in a log-mel spectrogram.
3. **Why `angry` is the easiest emotion (`0.6782` F1) while `happy` has the lowest recall (`0.3220`):**
   - `angry` voices produce sharp, strong bursts across frequency bands that stand out clearly. `happy` varies much more from speaker to speaker, so when an unseen actor expresses happiness softly it looks like `neutral`, and when strongly it looks like `fear` or `angry`.
4. **Why CREMA-D (`53.87%`) scores higher than RAVDESS (`38.64%`):**
   - About `88%` of training clips come from CREMA-D (`5,234` vs `748` RAVDESS clips), and RAVDESS clips are longer (`3.67s` median vs `2.50s`) and recorded at `48 kHz` in a studio, whereas the CNN only sees the first `3.0s` after trimming. With only `3` test actors in RAVDESS, individual speaker style strongly affects the score.

