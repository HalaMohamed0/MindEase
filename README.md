# MindEase: Stress Awareness & Wellness Assistant

> A Flask web app that estimates a stress category from 10 plain-language answers using a Random Forest model, and includes a **Voice Mood Journal** with speech-to-text and audio visualizations (waveform and STFT spectrogram).

Built by a student team for the **Advanced Multimedia** course and presented and discussed with our course instructor.

> **Educational project, not a medical tool.** MindEase does not diagnose anything. Its results reflect patterns in the training dataset only. If stress or low mood persists or feels hard to manage, please talk to a qualified professional or someone you trust. If you are in immediate danger, seek urgent local help.

<p align="center">
  <img src="docs/screenshots/01-stress-check-in.png" alt="MindEase home page with the stress check-in" width="85%">
</p>

---

## Table of contents
1. [Project overview](#project-overview)
2. [Problem statement](#problem-statement)
3. [Objectives](#objectives)
4. [Key features](#key-features)
5. [Screenshots and examples](#screenshots-and-examples)
6. [Technologies and tools](#technologies-and-tools)
7. [Architecture](#architecture)
8. [Repository structure](#repository-structure)
9. [Installation](#installation)
10. [Setup and configuration](#setup-and-configuration)
11. [Usage](#usage)
12. [Dataset](#dataset)
13. [Method](#method)
14. [Results](#results)
15. [Testing](#testing)
16. [Privacy and security](#privacy-and-security)
17. [Limitations](#limitations)
18. [Troubleshooting](#troubleshooting)
19. [Team](#team)
20. [License](#license)

---

## Project overview

MindEase combines two ways of reflecting on stress:

1. **Stress check-in:** the user answers 10 questions through readable dropdown choices (for example "Very poor sleep" to "Very good sleep"). The app converts each choice into the numeric code the model expects and predicts one of three categories: **Low, Moderate or High**. The result page also shows the model's score for each class and rule-based wellbeing suggestions that follow the answers given.
2. **Voice Mood Journal:** the user records a voice note in the browser (or uploads an audio file), reviews an editable transcript, and receives a short, keyword-based reflection with suggestions. For every saved recording the app also generates a **waveform** and an **STFT spectrogram**.

## Problem statement

Stress questionnaires often ask people to rate themselves on numeric scales (for example 0 to 27 for depression), which feels clinical and unnatural. Many people also find it easier to put their day into words than into numbers. MindEase explores a gentler approach: answer in everyday language, and optionally talk it out loud.

## Objectives

- Replace numeric rating scales with human-readable answers while still feeding a trained model the numeric inputs it was trained on.
- Estimate a stress category (Low / Moderate / High) with a machine-learning classifier and show its scores transparently.
- Offer small, practical, non-clinical wellbeing suggestions tied to the user's answers.
- Apply multimedia and signal-processing concepts (audio capture, WAV conversion, waveform, STFT spectrogram) in a usable application.
- Be honest about limits: educational use only, with clear disclaimers.

## Key features

| Feature | Details |
|---|---|
| Plain-language check-in | 10 dropdown questions, no numeric scales |
| ML prediction | Random Forest (300 trees) → Low / Moderate / High, with model scores per class |
| Tailored suggestions | Rule-based tips that follow the answers (sleep, anxiety, mood, study load, support, peer pressure, ...) |
| Voice recording or upload | Record in the browser or upload an audio file (max. 3 minutes) |
| Client-side audio conversion | Audio is converted in the browser to **mono 16 kHz WAV** before upload |
| Speech-to-text | English or Arabic **while recording**, via the browser's speech recognition service; uploaded audio uses a manually entered transcript |
| Reflection | Keyword-based themes, summary and suggestions (**no machine learning is used here**) |
| Audio visualization | Waveform and STFT spectrogram per recording (SciPy + Matplotlib), shown in the journal |
| Private by default | Each browser only sees its own notes; recordings are never served from a public folder |

## Screenshots and examples

**Example result** (demo answers chosen for illustration; they are not real user data):

<p align="center"><img src="docs/screenshots/02-result-and-suggestions.png" alt="Result page: High stress with model scores and suggestions" width="75%"></p>

**Voice Mood Journal recorder:**

<p align="center"><img src="docs/screenshots/03-voice-journal-recorder.png" alt="Voice Mood Journal recorder with language picker and transcript box" width="70%"></p>

**Audio visualizations generated for a saved recording** (waveform and STFT spectrogram of a 5-second voice note, produced by the app):

<p align="center">
  <img src="docs/screenshots/04-waveform.png" alt="Waveform" width="80%"><br>
  <img src="docs/screenshots/05-spectrogram-stft.png" alt="STFT spectrogram" width="80%">
</p>

The course presentation is included in [`docs/MindEase_Presentation.pptx`](docs/MindEase_Presentation.pptx).

## Technologies and tools

- **Language:** Python 3 (developed and tested on Python 3.12)
- **Backend:** Flask
- **Machine learning:** scikit-learn (Random Forest, pipeline with median imputation), pandas, NumPy, joblib
- **Signal processing and plots:** SciPy (WAV reading, STFT), Matplotlib
- **Front end:** HTML, CSS, vanilla JavaScript (MediaRecorder, Web Audio API, Web Speech API)
- **Testing:** pytest (21 automated tests)
- **Analysis:** Jupyter notebook (EDA, correlations, baseline model)

## Architecture

```
Browser                                         Flask server (website/app.py)
-------                                         -----------------------------
Check-in form ── word choices ────────────────► map choices → numeric codes
                                                 └► Random Forest pipeline (model/*.joblib)
Result page  ◄── category + scores + tips ────── └► rule-based recommendations

Microphone / audio file
  └► MediaRecorder / file picker
  └► Web Audio API: decode → mono 16 kHz WAV
  └► Web Speech API (live recording only) → editable transcript
  └► POST WAV + transcript ───────────────────► save WAV + metadata (private folder)
                                                 └► SciPy STFT + Matplotlib → waveform & spectrogram PNG
                                                 └► keyword rules → themes, reflection, suggestions
Journal page ◄── entries (audio, plots, reflection) shown only to the browser that saved them
```

The saved model is **not retrained while the site runs**. If the saved file cannot be loaded (for example because of a scikit-learn version mismatch), the app rebuilds the same 10-feature pipeline from the dataset at start-up.

## Repository structure

```
MindEase/
├── README.md
├── LICENSE
├── requirements.txt            # runtime dependencies
├── requirements-dev.txt        # + pytest
├── run.bat                     # Windows: install + start
├── run.sh                      # macOS / Linux: install + start
├── website/
│   ├── app.py                  # Flask app: routes, model loading, recommendations, voice journal
│   ├── templates/
│   │   ├── index.html          # stress check-in + results
│   │   └── voice_journal.html  # recorder + private journal history
│   └── static/
│       ├── style.css
│       ├── script.js           # check-in form behaviour
│       └── voice_journal.js    # recording, WAV conversion, speech-to-text
├── model/
│   ├── mindease_stress_model.joblib   # trained model package
│   └── train_model.py                 # rebuild + evaluate the model
├── data/
│   ├── StressLevelDataset.csv         # dataset (1,100 rows)
│   ├── mindease_cleaned.csv           # cleaned copy used in the notebook
│   ├── mindease_data_quality_report.csv
│   └── mindease_stress_correlations.csv
├── notebooks/
│   └── MindEase_Complete_Stress_EDA_Notebook.ipynb
├── docs/
│   ├── MindEase_Presentation.pptx
│   └── screenshots/
└── tests/
    ├── conftest.py
    └── test_app.py
```

## Installation

### Prerequisites
- **Python 3.11 or newer** (tested with 3.12). Check with `python --version`.
- **pip** (comes with Python).
- A recent **Chrome or Edge** browser for the Voice Journal (best support for recording and speech recognition).

### Steps

```bash
# 1. Get the code
git clone https://github.com/HalaMohamed0/MindEase.git
cd MindEase

# 2. (Recommended) create and activate a virtual environment
python -m venv .venv
#   Windows PowerShell:  .venv\Scripts\Activate.ps1
#   Windows cmd:         .venv\Scripts\activate.bat
#   macOS / Linux:       source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

> `scikit-learn` is pinned to the 1.8 series because the saved model was created with version 1.8.0.

## Setup and configuration

No configuration is required to run locally. Optional environment variables:

| Variable | Purpose | Default |
|---|---|---|
| `MINDEASE_DATA_DIR` | Folder where voice notes (audio, transcripts, plots) are stored | `website/instance/` |
| `MINDEASE_SECRET_KEY` | Flask secret key (not used by current features; never hard-coded) | random per start |

No API keys or accounts are needed.

## Running the project

```bash
python website/app.py
```

Then open <http://127.0.0.1:5000> in your browser. Keep the terminal open while using the site; press `Ctrl+C` to stop.

Shortcuts: double-click `run.bat` (Windows), or run `./run.sh` (macOS / Linux). Both install the dependencies and start the app.

## Usage

**Stress check-in**
1. Open the home page and choose the answer closest to your recent experience for each of the 10 questions.
2. Press **Show my results**.
3. Read your estimated category, the model scores for each class and the suggestions. Pick one small step to start with.

**Voice Mood Journal** (link in the page header, or `/voice-journal`)
1. Optionally give the note a title and choose the spoken language (English or Arabic).
2. Press **Start recording**, allow microphone access, speak, then press **Stop**. Speech-to-text fills the transcript box while you speak. Alternatively, choose an existing audio file and type or paste its transcript.
3. Review or edit the transcript, then press **Save my voice note**.
4. Your note appears in the history with the audio player, waveform, STFT spectrogram, a short reflection, themes and suggestions.

Microphone access needs permission and a secure context; `localhost` is supported.

## Dataset

- **File:** `data/StressLevelDataset.csv`, 1,100 rows, 20 input factors, target `stress_level` (0 = Low, 1 = Moderate, 2 = High).
- **Quality checks** (see `data/mindease_data_quality_report.csv`): no missing values, no duplicate rows, roughly balanced classes (Low 373, Moderate 358, High 369).
- **Factors** (value range in the data): anxiety level (0–21), self-esteem (0–30), mental health history (0–1), depression (0–27), headache (0–5), blood pressure (1–3), sleep quality (0–5), breathing problem (0–5), noise level (0–5), living conditions (0–5), safety (0–5), basic needs (0–5), academic performance (0–5), study load (0–5), teacher-student relationship (0–5), future career concerns (0–5), social support (0–3), peer pressure (0–5), extracurricular activities (0–5), bullying (0–5).
- **Source:** [Student Stress Factors: A Comprehensive Analysis](https://www.kaggle.com/datasets/rxnach/student-stress-factors-a-comprehensive-analysis) on Kaggle (uploaded by `rxnach`). License: see the Kaggle page.
- The dataset is used here for educational purposes only.

## Method

1. **Data preparation and EDA** (`notebooks/`): cleaning checks, class balance, and Spearman correlations with stress level. The strongest associations were self-esteem (−0.78), sleep quality (−0.76), bullying (+0.76), future career concerns (+0.75), depression (+0.75) and anxiety level (+0.74). These are correlations, not causes.
2. **Model:** scikit-learn pipeline = median imputation + `RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=42)`. The notebook analyses all 20 factors; the **website model uses 10 of them** as inputs: anxiety level, self-esteem, depression, sleep quality, academic performance, study load, future career concerns, social support, peer pressure and extracurricular activities.
3. **From words to numbers:** each dropdown choice maps to a representative numeric value inside the factor's real range. Factors scored 0–5 map directly to 0–5; social support maps to 0–3; anxiety, self-esteem and depression use five word bands (for example anxiety: Very low = 0, Low = 5, Moderate = 10, High = 15, Very high = 21). These are approximations of the original scales.
4. **Recommendations:** transparent rules that look at the answers and select matching tips.
5. **Voice journal:** the browser converts audio to mono 16 kHz WAV; the server computes the waveform and an STFT spectrogram (SciPy, Matplotlib). The reflection is **keyword matching on the transcript** (English and Arabic), not a machine-learning model, and it does not infer emotion from the sound of the voice.

## Results

Reproduce with `python model/train_model.py` (80/20 stratified split, `random_state=42`, 10 input features):

| Class | Precision | Recall | F1 |
|---|---|---|---|
| Low | 0.884 | 0.824 | 0.853 |
| Moderate | 0.855 | 0.903 | 0.878 |
| High | 0.880 | 0.892 | 0.886 |
| **Overall** | | | **Accuracy 0.873, macro F1 0.872** |

5-fold stratified cross-validation: **macro F1 0.878 ± 0.015**.

> These numbers measure how well the model separates classes **in this dataset**. They do not show how it would perform on real users, and the dropdown-to-number mapping adds further approximation. Model scores in the app are not clinically validated probabilities.

## Testing

```bash
pip install -r requirements-dev.txt
python -m pytest
```

The suite (21 tests) covers: model loading and the 10 inputs; high/low-stress classification examples; score output; missing/invalid answers; recommendation rules; English, Arabic and neutral transcript analysis; saving a voice note with audio and plots; per-browser privacy; no public access to recordings; no duplicate save on refresh; rejection of missing transcripts, non-WAV files, corrupt audio and notes over 3 minutes; and HTML escaping of transcripts.

Tests use a temporary data folder and never touch real recordings. Browser behaviour (microphone capture and live speech-to-text) depends on the browser and was not covered by automated tests.

## Privacy and security

- Voice notes, transcripts and plots stay **on the computer running MindEase**, in an instance folder that is git-ignored. They are never committed and never served from `/static`.
- Each browser receives a random id (cookie) and only sees and can only fetch **its own** notes. This is a privacy measure for shared use, **not full user authentication**.
- Automatic speech transcription uses your browser's own speech service and may need an internet connection; check your browser's privacy terms.
- No API keys, passwords or personal data are stored in this repository.
- The app is designed for local, single-machine use. Before any public deployment you would additionally need HTTPS, proper authentication and storage/retention rules.

## Limitations

- Educational estimate only; not validated for clinical or real-world use.
- Trained on one dataset of 1,100 records; generalization is unknown.
- Dropdown answers are mapped to representative numeric values, so they only approximate the original scales.
- The reflection is keyword-based and can miss context or nuance.
- Live speech-to-text depends on the browser; Chrome and Edge work best. Uploaded audio needs a manual transcript.
- Notes are tied to the browser cookie; clearing cookies hides previously saved notes from the interface.

## Troubleshooting

| Problem | What to do |
|---|---|
| `ModuleNotFoundError` | Activate your virtual environment and run `pip install -r requirements.txt` |
| "Model not ready" | Make sure `model/mindease_stress_model.joblib` exists; otherwise keep `data/StressLevelDataset.csv` so the app can rebuild it |
| Microphone button does nothing | Allow microphone permission; use `http://127.0.0.1:5000` or `localhost`; try Chrome/Edge |
| No automatic transcript | Your browser may not support speech recognition: type or paste your words in the transcript box |
| Port 5000 already in use | Stop the other program using it, or change the port at the bottom of `website/app.py` |

## Team

Built by **Menna Yasser**, **Nour Ahmed**, **Yasmine Mohamed** and **Hala Mohamed**.

Thank you to our course instructor for the time and discussion during the project presentation.

## License

Released under the [MIT License](LICENSE).
