# MindEase: Stress Awareness & Wellness Assistant

MindEase is a stress-awareness web application built for our **Advanced Multimedia** course. Users describe how they feel in plain words, get an estimated stress category from a trained machine-learning model, and can keep a **Voice Mood Journal** with speech-to-text and audio visualizations.

> **Educational project, not a medical tool.** MindEase does not diagnose anything. Its results reflect patterns in the training dataset. If stress or low mood persists or feels hard to manage, please talk to a qualified professional or someone you trust.

---

## Features

### 1. Stress check-in
- 10 questions answered through readable dropdown choices (no numeric scales).
- `app.py` translates every choice into the numeric code the model expects; the saved model is not retrained at runtime.
- Result page shows the predicted category (**Low / Moderate / High**), model scores per class, and rule-based wellbeing suggestions that follow the answers given.

### 2. Voice Mood Journal
- Record in the browser or upload an existing audio file (maximum 3 minutes per note).
- Audio is converted client-side to **mono 16 kHz WAV** before upload.
- **English or Arabic speech-to-text while recording**, using the browser's speech recognition service (best supported in Chrome and Edge). For uploaded audio, the transcript is typed or pasted manually.
- The transcript is editable. A short reflection, themes and suggestions are generated with **simple keyword rules, not machine learning**.

### 3. Audio visualization & signal processing
For every saved recording the app generates, with SciPy and Matplotlib:
- a **waveform** (normalized amplitude over time)
- an **STFT spectrogram** (frequency content over time)

---

## Machine learning

| | |
|---|---|
| Dataset | `StressLevelDataset.csv`: 1,100 records, 20 input factors, target `stress_level` (0 = Low, 1 = Moderate, 2 = High) |
| Data quality | No missing values, no duplicate rows, roughly balanced classes |
| Model | Random Forest (300 trees, `class_weight="balanced"`) in a scikit-learn pipeline with median imputation |
| App inputs | 10 selected factors: anxiety level, self-esteem, depression, sleep quality, academic performance, study load, future career concerns, social support, peer pressure, extracurricular activities |
| Held-out test set (20%, stratified, `random_state=42`) | **87.3% accuracy, 0.872 macro F1** |
| 5-fold cross-validation | **0.878 ± 0.015 macro F1** |

The analysis notebook (`MindEase_Complete_Stress_EDA_Notebook.ipynb`) covers cleaning, exploratory analysis, Spearman correlations and a Random Forest baseline. The strongest associations with stress level were self-esteem (−0.78), sleep quality (−0.76), bullying (+0.76), career concerns (+0.75), depression (+0.75) and anxiety (+0.74). These are correlations, not causes.

> Scores are measured on our own dataset and are an educational estimate. They do not show how the model would perform on real users.

---

## Tech stack
Python · Flask · scikit-learn · pandas · NumPy · SciPy · Matplotlib · HTML / CSS / JavaScript (Web Audio API, MediaRecorder, Web Speech API)

---

## Project structure

```
MindEase/
├── mindease_stress_model.joblib      # trained model package
├── StressLevelDataset.csv            # dataset (also used as a rebuild fallback)
├── MindEase_Complete_Stress_EDA_Notebook.ipynb
└── website/
    ├── app.py
    ├── requirements.txt
    ├── run.bat                       # Windows helper
    ├── templates/
    │   ├── index.html
    │   └── voice_journal.html
    └── static/
        ├── style.css
        ├── script.js
        └── voice_journal.js
```

The model and dataset can sit next to `app.py` or in the folder above it. If the saved model cannot be loaded (for example because of a scikit-learn version mismatch), the app rebuilds the same pipeline from the dataset automatically.

---

## Run locally

```bash
cd website
pip install -r requirements.txt
python app.py
```

Then open <http://127.0.0.1:5000>.

On Windows you can also double-click `run.bat`.

The microphone needs permission and a secure context; `localhost` works.

---

## Privacy note

Voice recordings, transcripts and generated plots are stored **locally** (`instance/voice_entries` and `static/voice_entries`). The Voice Journal page lists every saved entry, so this version is intended for **single-user, local use**. It should not be deployed publicly as is.

Automatic transcription uses the browser's own speech service and may require an internet connection; see your browser's privacy terms.

---

## Team

Built by **Menna Yasser**, **Nour Ahmed**, **Yasmine Mohamed** and the project author, and presented and discussed with our course instructor.

---

## License

Educational use. Add a license here if you plan to share the code publicly.
