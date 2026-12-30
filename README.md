# Sign Language Practice Coach

Machine Learning final project, Group 28: 王文俊, 邱品寧, 鄧成輝, 陳泰綺

A learner picks an ASL sign, performs it on camera, and the coach does two separate things:

1. **Recognition:** names the sign that was performed.
2. **Diagnosis:** compares the attempt with correct examples of the chosen sign and names the part that differs (handshape, location, movement or palm orientation), for example "Straighten your ring finger".

It covers 26 letters (photos) and 25 one-handed word signs (videos), and works on MediaPipe landmarks. It is a course project, not a tested learning tool.

```
photo / video -> MediaPipe landmarks -> normalization -+-> recognizer (MLP for letters, GRU for words) -> sign
                                                       +-> feedback module (+ sign the learner chose)  -> one message
```

## Repository layout

```
code/         helper modules used by the notebooks and the demo
notebooks/    the full pipeline, 01 to 12 (with 02b, 03b, 03c)
demo/         webcam demo
results/      saved models and result files
requirements.txt
```

| Module in `code/` | Content |
|:---|:---|
| `hand_features.py` | 23 hand features (joint bends, spreads, thumb, palm direction) |
| `feedback_rules.py` | Letter scores, thresholds and messages |
| `synthetic_mistakes.py` | Rule-based letter mistakes for testing |
| `word_data.py` | Cleaning, body coordinates and resampling of word videos |
| `word_model.py` | GRU and its input features |
| `word_feedback.py` | DTW alignment, part scores and word messages (version 4, final) |
| `word_feedback_v3.py` | Version 3, used for the synthetic-mistake results in Notebook 05 |

## Quick start: the demo

The trained models are included, so the demo needs no dataset and no training.

```bash
cd demo
bash run_demo.sh                                       # webcam
bash run_demo.sh --image photo.jpg --target A          # one photo of a letter
bash run_demo.sh --video clip.mp4 --target mom         # one video of a word
```

The first run creates a virtual environment, installs the packages and downloads two MediaPipe model files (about 21 MB), so it needs internet. The script is for macOS and Linux. On a minimal Linux install, MediaPipe may also need `sudo apt install libegl1 libgles2`. On Windows, run `pip install -r requirements.txt` and `python sign_coach_demo.py` inside `demo/`.

| Key | Action |
|:---|:---|
| TAB | Switch between letters and words |
| A to Z | Letter mode: choose the letter to practise |
| `,` and `.` | Word mode: previous or next word |
| SPACE | Letter: check it. Word: countdown, then sign for 2.5 s |
| 0 | No target: judge against whatever is recognized |
| ESC | Quit |

The demo was tested on recorded videos and a photo. It has not been run live with a webcam.

## Running the notebooks

We used Google Colab with the project folder in Google Drive.

1. Put this repository at `My Drive/Machine Learning Project`, or change `PROJECT_DIR` in the settings cell at the top of each notebook. Outside Colab, set the environment variable `PROJECT_DIR` to the repository folder.
2. The notebooks install the packages that Colab lacks. Elsewhere, run `pip install -r requirements.txt`.
3. Notebooks 01 and 04 download from Kaggle and need a Kaggle API key, stored as a Colab secret. Each notebook explains this in its first cell.
4. A GPU helps for 04, 07, 09 and 10.

### Datasets (not included)

| Dataset | Used in | Source |
|:---|:---|:---|
| ASL Alphabet | 01 to 03c | https://www.kaggle.com/datasets/grassknoted/asl-alphabet |
| Google Isolated Sign Language Recognition | 04, 05, 07 to 12 | https://www.kaggle.com/competitions/asl-signs (accept the rules first, about 40 GB in full) |
| ASL Citizen | 06 | https://www.microsoft.com/en-us/research/project/asl-citizen/ (06 downloads only our 25 signs) |
| Team photos and clips | 03b, 03c, 11, 12 | Our own recordings, not included for privacy |
| ASL Citizen is licensed for non-commercial research use only, so it is not included here. Download it from the Microsoft page above. |

### Run order

Run in this order, because later notebooks read files that earlier ones write.

| Notebook | What it does | Main outputs in `results/` |
|:---|:---|:---|
| 01 | Landmarks from letter photos | `landmarks/` |
| 02 | Letter classifier (MLP) | `models/letter_classifier.joblib` |
| 02b | Optional check on one photo | None |
| 03 | Letter feedback, tested on synthetic mistakes | `models/letter_feedback.joblib`, `feedback/` |
| 03b | Letter models on team photos (new people) | `feedback/team_photos_summary.json` |
| 03c | Letters re-learned with team photos | `models/*_team.joblib`, `team_learned/` |
| 04 | Word recognition (GRU), split by signer | `models/word_gru.pt`, `words/` |
| 05 | Word feedback, tested on synthetic mistakes | `models/word_feedback.joblib`, `words/feedback_full/` |
| 06 | Outside test on ASL Citizen | `external/` |
| 07 | GRU, LSTM and Transformer, 27 runs | `words/compare_full/` |
| 08 | Clustering of signing styles | `words/clustering_full/` |
| 09 | Autoencoder as a mistake detector | `words/autoencoder_full/` (not included) |
| 10 | Self-supervised pretraining | Not included |
| 11 | Coach on real team clips | `team/` |
| 12 | Extra checks after an outside review | `review/` (not included) |

Notes:

- Most notebooks are saved with the outputs of our Colab runs. 02b, 09, 10 and 12 are included without outputs.
- Splits use seed 42, and Notebook 07 uses seeds 42, 1 and 2. Words are split by signer: 14 train, 3 validation, 4 test.
- Notebook 05 writes version 3 of `code/word_feedback.py`. Notebook 11 replaces it with version 4, so run 11 after 05.
- The saved Notebook 03c run used 374 items covering 25 letters, including frames from J and Z videos. An earlier run used 353 photos of 23 letters, and its result file was not kept.
- Large intermediate files (landmark tables and video sequences) are not included. Notebooks 01, 04 and 06 create them.

## Main results

| Test | Result | File |
|:---|:---|:---|
| Letters, same signer as in training | 99.2% top-1 | `models/letter_classifier_summary.json` |
| Letters, trained on one team member and tested on the other (38 photos, 7 letters) | 68.4% top-1 | `team_learned/summary.json` |
| Words, 4 unseen signers | 88.7% top-1 (1,503 of 1,694) | `words/word_recognition_metrics_full.json` |
| Words, ASL Citizen, 45 other signers | 86.6% top-1 (741 of 856) | `external/asl_citizen_metrics_full.json` |
| Word feedback, synthetic mistakes | 41.0% detected, 7.0% false flags | `words/feedback_full/word_feedback_metrics.json` |
| Word feedback, real clips from one signer | 13 of 20 mistakes detected, 3 of 8 correct clips flagged | `team/team_metrics_trim0.6.json` |

## Known limitations

- Feedback was tested mostly on synthetic mistakes. The real test is small and has one signer.
- Handshape feedback worked best. Location and palm orientation did not work well.
- Letter recognition is not shown to work for new people.
- Two-handed signs are not supported. The coach says it cannot assess them.
- We did not test whether the feedback helps people learn.

Each member's tasks and percentage share are listed in the Contributions section of our final report.
