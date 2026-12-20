"""MindEase: stress-awareness web app with a Voice Mood Journal.

Educational project. Nothing here is a medical diagnosis.

Routes
------
/                    Stress check-in (10 questions -> Random Forest -> category + tips)
/voice-journal       Record/upload a voice note, add a transcript, get a keyword-based reflection
/voice-audio/<id>    Stream a saved recording (only to the browser that saved it)
/voice-plot/<id>/<kind>  Waveform / spectrogram PNG for a saved recording (same rule)
"""
import json
import os
import re
import secrets
import uuid
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.io import wavfile
from scipy.signal import stft
from flask import Flask, abort, make_response, redirect, render_template, request, send_file, url_for

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

app = Flask(__name__)
# No sessions or flash messages are used, but a key is set from the environment
# (never hard-coded) in case they are added later.
app.secret_key = os.environ.get("MINDEASE_SECRET_KEY") or secrets.token_hex(32)
app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024

BASE_DIR = Path(__file__).resolve().parent

# Voice journal data (audio, transcripts, plots) stays on this machine. By default it
# lives in website/instance/; set MINDEASE_DATA_DIR to store it elsewhere.
# It is git-ignored and is never served from /static.
DATA_ROOT = Path(os.environ.get("MINDEASE_DATA_DIR") or BASE_DIR / "instance")
VOICE_DIR = DATA_ROOT / "voice_entries"
VOICE_PLOTS_DIR = VOICE_DIR / "plots"
VOICE_DIR.mkdir(parents=True, exist_ok=True)
VOICE_PLOTS_DIR.mkdir(parents=True, exist_ok=True)
OWNER_COOKIE = "mindease_owner"
MAX_VOICE_SECONDS = 180

MODEL_NAME = "mindease_stress_model.joblib"
DATA_NAME = "StressLevelDataset.csv"
TARGET = "stress_level"

# The 10 inputs of the deployed model. Used only if the saved model cannot be loaded
# and has to be rebuilt, so the site keeps asking the same 10 questions.
MODEL_FEATURES = [
    "anxiety_level", "self_esteem", "depression", "sleep_quality",
    "academic_performance", "study_load", "future_career_concerns",
    "social_support", "peer_pressure", "extracurricular_activities",
]

# Where the model/dataset may be: next to app.py, one level up, or in model/ and data/.
SEARCH_DIRS = [BASE_DIR, BASE_DIR.parent, BASE_DIR.parent / "model", BASE_DIR.parent / "data"]

# Each visible choice is translated to the numeric code expected by the trained model.
# The model itself remains unchanged.
SCALE_0_5 = [
    ("Not at all", 0), ("A little", 1), ("Mildly", 2),
    ("Moderately", 3), ("A lot", 4), ("Extremely", 5)
]
YES_NO = [("No", 0), ("Yes", 1)]
ANXIETY_CHOICES = [
    ("Very low", 0), ("Low", 5), ("Moderate", 10),
    ("High", 15), ("Very high", 21)
]
DEPRESSION_CHOICES = [
    ("Very low", 0), ("Low", 6), ("Moderate", 13),
    ("High", 20), ("Very high", 27)
]
SELF_ESTEEM_CHOICES = [
    ("Very low", 0), ("Low", 8), ("Moderate", 15),
    ("High", 23), ("Very high", 30)
]
SOCIAL_SUPPORT_CHOICES = [
    ("No support", 0), ("Low support", 1),
    ("Some support", 2), ("Strong support", 3)
]
BLOOD_PRESSURE_CHOICES = [
    ("Low category", 1), ("Middle category", 2), ("High category", 3)
]

QUESTIONS = {
    "anxiety_level": ("How often do you feel worried or anxious?", "Choose the answer closest to your recent experience.", ANXIETY_CHOICES),
    "self_esteem": ("How confident and positive do you feel about yourself?", "Choose how you generally feel about yourself.", SELF_ESTEEM_CHOICES),
    "mental_health_history": ("Have you previously experienced mental-health difficulties?", "This is only background context; it does not diagnose anything.", YES_NO),
    "depression": ("How often have you felt low in mood or lost interest recently?", "This asks about feelings, not a medical diagnosis.", DEPRESSION_CHOICES),
    "headache": ("How often do you experience headaches?", "Think about your recent days.", SCALE_0_5),
    "blood_pressure": ("Which category best matches the blood-pressure response in your questionnaire?", "Choose the category used by the questionnaire; this is not a medical reading.", BLOOD_PRESSURE_CHOICES),
    "sleep_quality": ("How would you describe your sleep quality?", "From poor sleep to very good sleep.", [
        ("Very poor", 0), ("Poor", 1), ("Below average", 2),
        ("Average", 3), ("Good", 4), ("Very good", 5)
    ]),
    "breathing_problem": ("How often do you experience breathing discomfort?", "If you have severe or sudden breathing difficulty, seek urgent medical help.", SCALE_0_5),
    "noise_level": ("How much does noise disturb your daily life or studying?", "Choose how disturbing your environment feels.", SCALE_0_5),
    "living_conditions": ("How comfortable are your current living conditions?", "From very difficult to very comfortable.", [
        ("Very difficult", 0), ("Difficult", 1), ("Somewhat difficult", 2),
        ("Acceptable", 3), ("Comfortable", 4), ("Very comfortable", 5)
    ]),
    "safety": ("How safe do you feel in your surroundings?", "Choose the option that best describes your feeling of safety.", [
        ("Not safe at all", 0), ("Slightly safe", 1), ("Somewhat safe", 2),
        ("Moderately safe", 3), ("Very safe", 4), ("Completely safe", 5)
    ]),
    "basic_needs": ("How easily can you meet your basic daily needs?", "For example, food, rest, and essential resources.", [
        ("Very difficult", 0), ("Difficult", 1), ("Somewhat difficult", 2),
        ("Manageable", 3), ("Easy", 4), ("Very easy", 5)
    ]),
    "academic_performance": ("How do you feel about your academic performance?", "Choose the description that best matches your experience.", [
        ("Very poor", 0), ("Poor", 1), ("Below average", 2),
        ("Average", 3), ("Good", 4), ("Very good", 5)
    ]),
    "study_load": ("How heavy is your current study workload?", "Choose how demanding your workload feels.", SCALE_0_5),
    "teacher_student_relationship": ("How would you describe your relationship with teachers or instructors?", "From very difficult to very supportive.", [
        ("Very difficult", 0), ("Difficult", 1), ("Neutral", 2),
        ("Good", 3), ("Very good", 4), ("Excellent", 5)
    ]),
    "future_career_concerns": ("How worried are you about your future career?", "Choose the level that best describes your concern.", SCALE_0_5),
    "social_support": ("How much support do you receive from people around you?", "Support may come from friends, family, or others you trust.", SOCIAL_SUPPORT_CHOICES),
    "peer_pressure": ("How much pressure do you feel from friends or people your age?", "Choose how strongly this affects you.", SCALE_0_5),
    "extracurricular_activities": ("How involved are you in activities outside studying?", "For example, hobbies, sports, volunteering, or clubs.", [
        ("Not involved", 0), ("A little", 1), ("Somewhat", 2),
        ("Moderately", 3), ("Very involved", 4), ("Highly involved", 5)
    ]),
    "bullying": ("How often do you experience bullying or hurtful treatment?", "If this is happening, you deserve support and do not have to handle it alone.", SCALE_0_5),
}

def find_file(name):
    for folder in SEARCH_DIRS:
        for candidate in (folder / name, *folder.glob(f"*{name}")):
            if candidate.is_file():
                return candidate
    return None

def retrain_from_dataset(data_path, features):
    """Fallback: rebuild the same pipeline when the saved model cannot be loaded here."""
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline

    df = pd.read_csv(data_path)
    pipe = Pipeline([
        ("preprocessor", ColumnTransformer([
            ("numeric", Pipeline([("imputer", SimpleImputer(strategy="median"))]), features)])),
        ("classifier", RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=42)),
    ])
    pipe.fit(df[features], df[TARGET])
    return {"model": pipe, "feature_names": features, "target_column": TARGET}

def load_model():
    model_path = find_file(MODEL_NAME)
    if model_path is None:
        return None, (f"Model file not found. Put {MODEL_NAME} next to app.py or in the folder above it.")
    try:
        package = joblib.load(model_path)
        if not isinstance(package, dict) or "model" not in package or "feature_names" not in package:
            return None, "The saved model package must contain 'model' and 'feature_names'."
        print(f"[MindEase] Loaded model: {model_path}")
        return package, None
    except Exception as exc:
        print(f"[MindEase] Could not load saved model ({exc}).")
        data_path = find_file(DATA_NAME)
        if data_path is None:
            return None, (f"Could not load the model (likely a scikit-learn version mismatch): {exc}. "
                          f"Put {DATA_NAME} next to app.py so it can be rebuilt automatically.")
        try:
            print("[MindEase] Rebuilding the same model from the dataset ...")
            return retrain_from_dataset(data_path, MODEL_FEATURES), None
        except Exception as exc2:
            return None, f"Could not load or rebuild the model: {exc2}"

model_package, model_error = load_model()

def readable_name(name):
    return str(name).replace("_", " ").strip().title()

def get_question(feature):
    if feature in QUESTIONS:
        prompt, hint, choices = QUESTIONS[feature]
    else:
        # A readable fallback for any additional numeric model feature.
        prompt = f"Choose the level that best describes: {readable_name(feature)}"
        hint = "Choose the closest description."
        choices = SCALE_0_5
    return {"name": feature, "title": prompt, "hint": hint, "choices": choices}

def get_recommendations(values):
    """Rule-based wellness suggestions from the person's selected answers."""
    recs = []

    def add(key, title, body, action):
        recs.append({"key": key, "title": title, "body": body, "action": action})

    if values.get("anxiety_level", 0) >= 10:
        add("anxiety", "When worries feel overwhelming",
            "Try a slow breathing exercise: breathe in gently, then breathe out a little longer. Write down the worry and one small action you can take today.",
            "Try 2 minutes of slow breathing, then choose one manageable next step.")
    if values.get("self_esteem", 30) <= 10:
        add("confidence", "Build confidence gradually",
            "Notice one thing you handled well today. Set a small realistic goal and avoid measuring your progress against other people's lives.",
            "Write down one small achievement before the end of the day.")
    if values.get("mental_health_history", 0) == 1:
        add("support", "Keep your support close",
            "If you have someone you trust or a professional who has supported you before, consider checking in with them when things feel difficult.",
            "Reach out to a trusted person; you do not need to explain everything at once.")
    if values.get("depression", 0) >= 13:
        add("mood", "Care for your mood",
            "Try a gentle routine with one small activity, daylight, food, and contact with someone supportive. Persistent low mood deserves compassionate support.",
            "Choose one small activity today. If low mood continues or affects daily life, speak with a qualified mental-health professional.")
    if values.get("headache", 0) >= 3:
        add("headache", "Respond to headaches kindly",
            "Take a screen break, drink water, rest somewhere comfortable, and notice whether stress, sleep, or long screen time may be contributing.",
            "Pause for a short break. Seek medical advice for frequent, severe, new, or worsening headaches.")
    if values.get("sleep_quality", 5) <= 2:
        add("sleep", "Make sleep easier",
            "Keep a consistent bedtime where possible, reduce bright screens before bed, and create a quiet wind-down routine.",
            "Try a 20–30 minute wind-down routine tonight.")
    if values.get("breathing_problem", 0) >= 3:
        add("breathing", "Pay attention to breathing discomfort",
            "Move to a comfortable place and avoid triggers if you know them. Stress can affect how breathing feels, but breathing symptoms can have other causes.",
            "If breathing difficulty is sudden, severe, or worsening, seek urgent medical help; otherwise discuss recurring symptoms with a clinician.")
    if values.get("noise_level", 0) >= 3:
        add("noise", "Reduce environmental noise",
            "If possible, choose a quieter study spot, use short focus periods, or let people nearby know when you need quiet.",
            "Try one 25-minute focus session in the quietest available place.")
    if values.get("living_conditions", 5) <= 2:
        add("living", "Create one comfortable corner",
            "You may not be able to change everything around you. Start with one small area or routine that feels calmer and more manageable.",
            "Make one small adjustment to your space that improves comfort or privacy.")
    if values.get("safety", 5) <= 2:
        add("safety", "Prioritize feeling safe",
            "Your sense of safety matters. Consider telling someone trustworthy or contacting an appropriate local support service if your surroundings feel unsafe.",
            "Identify one trusted person or safe place you can turn to.")
    if values.get("basic_needs", 5) <= 2:
        add("needs", "Start with basic needs",
            "Stress is harder to manage when essential needs are not met. Focus on one immediate need such as a meal, water, rest, or asking for practical help.",
            "Choose the most urgent basic need and take one step toward meeting it.")
    if values.get("academic_performance", 5) <= 2:
        add("academic", "Make studying feel manageable",
            "A difficult academic period does not define your ability. Break one topic into smaller parts and ask a classmate, instructor, or tutor for clarification.",
            "Study one small topic for 20 minutes, then take a break.")
    if values.get("study_load", 0) >= 3:
        add("studyload", "Reduce study overload",
            "List your tasks, choose the most important one, and divide it into short steps. Leave realistic breaks between study sessions.",
            "Write a three-item priority list for today; start with the smallest useful task.")
    if values.get("teacher_student_relationship", 5) <= 2:
        add("teacher", "Get support with academic communication",
            "If a course or interaction feels difficult, consider asking a trusted instructor, advisor, or student-support contact for a clear next step.",
            "Prepare one specific question and ask for help with it.")
    if values.get("future_career_concerns", 0) >= 3:
        add("career", "Make career worries smaller",
            "You do not need to plan your whole future today. Explore one role, skill, or opportunity and focus on a small action you can control.",
            "Spend 15 minutes exploring one career path or skill.")
    if values.get("social_support", 3) <= 1:
        add("social", "Build a little connection",
            "Choose one person you feel reasonably comfortable with. A short message or shared activity can be a first step toward connection.",
            "Send a simple check-in message to someone you trust.")
    if values.get("peer_pressure", 0) >= 3:
        add("peer", "Set boundaries with peer pressure",
            "You are allowed to make choices that fit your values. Practice a short response such as 'I am not comfortable with that' or 'I will decide for myself.'",
            "Think of one boundary you want to communicate clearly.")
    if values.get("extracurricular_activities", 0) <= 1:
        add("activities", "Make room for an enjoyable activity",
            "A hobby or light movement can provide a useful break from study and routine. It does not need to be productive or impressive.",
            "Choose one enjoyable 10-minute activity this week.")
    if values.get("bullying", 0) >= 2:
        add("bullying", "You do not have to handle bullying alone",
            "Tell a trusted adult, family member, student advisor, or responsible authority. If it is safe, keep a record of incidents. Avoid confronting someone alone if that could put you at risk.",
            "Reach out to one trusted person and explain what has been happening.")

    if not recs:
        add("maintain", "Keep supporting your wellbeing",
            "Your selected answers do not flag a specific area for extra suggestions. Keep a steady sleep routine, take breaks, stay connected, and make time for activities you enjoy.",
            "Choose one healthy habit you would like to maintain this week.")

    return recs

def stress_result(predicted_class):
    try:
        key = int(predicted_class)
    except (TypeError, ValueError):
        key = predicted_class
    mapping = {
        0: ("Low stress", "low", "Your answers match patterns associated with a lower stress level in the project dataset."),
        1: ("Moderate stress", "moderate", "Your answers match patterns associated with a moderate stress level in the project dataset."),
        2: ("High stress", "high", "Your answers match patterns associated with a higher stress level in the project dataset."),
    }
    return mapping.get(key, (f"Predicted category: {predicted_class}", "neutral", "This is the category returned by the model."))

@app.route("/", methods=["GET", "POST"])
def index():
    features = model_package.get("feature_names", []) if model_package else []
    questions = [get_question(f) for f in features]
    prediction = None
    probabilities = []
    recommendations = []
    error = None  # problem with the submitted answers; model_error is a model-loading problem
    selected_labels = {}

    if request.method == "POST" and model_package:
        try:
            values = {}
            for question in questions:
                feature = question["name"]
                selected = request.form.get(feature, "")
                options = {str(value): (label, value) for label, value in question["choices"]}
                if selected not in options:
                    raise ValueError(f"Please answer: {question['title']}")
                label, numeric_value = options[selected]
                values[feature] = numeric_value
                selected_labels[feature] = label

            input_df = pd.DataFrame([values], columns=features)
            model = model_package["model"]
            predicted = model.predict(input_df)[0]
            prediction = stress_result(predicted)
            recommendations = get_recommendations(values)

            if hasattr(model, "predict_proba"):
                probability_values = model.predict_proba(input_df)[0]
                classifier = model.named_steps.get("classifier") if hasattr(model, "named_steps") else None
                classes = getattr(classifier, "classes_", getattr(model, "classes_", range(len(probability_values))))
                for cls, prob in zip(classes, probability_values):
                    label = stress_result(cls)[0]
                    probabilities.append({"label": label, "value": round(float(prob) * 100, 1)})
        except Exception as exc:
            error = str(exc)

    return render_template(
        "index.html",
        questions=questions,
        model_ready=model_package is not None,
        model_error=model_error,
        error=error,
        prediction=prediction,
        probabilities=probabilities,
        recommendations=recommendations,
        selected_labels=selected_labels,
    )

def analyze_voice_transcript(transcript):
    """A small, transparent keyword-based reflection; this is not an ML model."""
    text = (transcript or "").strip().lower()
    themes = []
    suggestions = []
    summaries = []

    groups = {
        "Stress or pressure": ["stress", "stressed", "pressure", "overwhelmed", "anxious", "anxiety", "قلق", "متوترة", "متوتر", "ضغط", "مضغوطة", "مضغوط", "مرهقة", "مرهق"],
        "Study or work": ["study", "studying", "exam", "assignment", "university", "work", "deadline", "مذاكرة", "الدراسة", "امتحان", "جامعة", "شغل", "العمل", "تسليم"],
        "Sleep or tiredness": ["sleep", "sleeping", "tired", "exhausted", "insomnia", "نوم", "بنام", "تعبانة", "تعبان", "إرهاق", "ارهاق", "مش بنام"],
        "Low mood": ["sad", "sadness", "unhappy", "lonely", "upset", "حزينة", "حزين", "زعلانة", "زعلان", "وحيدة", "مخنوقة"],
        "Positive moments": ["happy", "good day", "grateful", "proud", "excited", "مبسوطة", "مبسوط", "فرحانة", "فرحان", "فخورة", "فخور", "الحمد لله"]
    }
    for theme, keywords in groups.items():
        if any(word in text for word in keywords):
            themes.append(theme)

    if "Stress or pressure" in themes:
        summaries.append("You mentioned feeling pressure or worry.")
        suggestions.extend([
            "Choose one small task and break it into manageable steps.",
            "Take a short pause and try a few slow, comfortable breaths."
        ])
    if "Study or work" in themes:
        summaries.append("Study or work responsibilities came up in your note.")
        suggestions.append("Write down your top two priorities and focus on one at a time.")
    if "Sleep or tiredness" in themes:
        summaries.append("You mentioned sleep or feeling tired.")
        suggestions.append("If possible, keep a regular bedtime and give yourself time to rest.")
    if "Low mood" in themes:
        summaries.append("You used words related to a difficult or low moment.")
        suggestions.append("Consider talking with someone you trust about what has been happening.")
    if "Positive moments" in themes:
        summaries.append("You also mentioned some positive feelings or moments.")
        suggestions.append("Make a note of what helped create that positive moment so you can revisit it.")

    if not summaries:
        summaries.append("Your note has been saved. No specific topic stood out from the simple keyword check, but writing or speaking about your day can still be useful.")
    if not suggestions:
        suggestions.append("Think about one small thing that would make tomorrow a little easier or more enjoyable.")

    # Keep the result concise and avoid repeating the same suggestion.
    return {
        "summary": " ".join(summaries),
        "themes": themes,
        "suggestions": list(dict.fromkeys(suggestions))[:4]
    }


def get_owner_id():
    """Return (owner_id, is_new). Each browser gets a random id stored in a cookie,
    so a visitor only ever sees their own voice notes."""
    value = request.cookies.get(OWNER_COOKIE, "")
    if re.fullmatch(r"[0-9a-f]{32}", value):
        return value, False
    return uuid.uuid4().hex, True


def with_owner_cookie(response, owner_id, is_new):
    if is_new:
        response.set_cookie(OWNER_COOKIE, owner_id, max_age=60 * 60 * 24 * 365,
                            httponly=True, samesite="Lax")
    return response


def read_entry(entry_id):
    """Load one entry's metadata, or None if the id is invalid or missing."""
    if not re.fullmatch(r"[0-9a-f]{32}", entry_id or ""):
        return None
    try:
        return json.loads((VOICE_DIR / f"{entry_id}.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def load_voice_entries(owner_id):
    """Return this visitor's saved voice journal entries, newest first."""
    entries = []
    for metadata_path in VOICE_DIR.glob("*.json"):
        try:
            item = json.loads(metadata_path.read_text(encoding="utf-8"))
            if item.get("owner") != owner_id:
                continue
            if (VOICE_DIR / item.get("audio_file", "")).is_file():
                item["analysis"] = analyze_voice_transcript(item.get("transcript", ""))
                item["has_plots"] = all(
                    (VOICE_PLOTS_DIR / f"{item['id']}_{kind}.png").is_file()
                    for kind in ("waveform", "spectrogram"))
                entries.append(item)
        except (OSError, ValueError, TypeError):
            continue
    return sorted(entries, key=lambda item: item.get("created_at", ""), reverse=True)


def create_audio_visualizations(audio_path, entry_id):
    """Create a time-domain waveform and STFT spectrogram for a WAV file."""
    sample_rate, audio = wavfile.read(str(audio_path))
    if audio.ndim > 1:
        audio = audio.astype(np.float32).mean(axis=1)
    else:
        audio = audio.astype(np.float32)

    if audio.size == 0 or sample_rate <= 0:
        raise ValueError("The audio file is empty or invalid.")
    duration = len(audio) / float(sample_rate)
    if duration > MAX_VOICE_SECONDS:
        raise ValueError(f"Please keep each voice note to {MAX_VOICE_SECONDS // 60} minutes or less.")

    peak = float(np.max(np.abs(audio)))
    if peak > 0:
        normalized = audio / peak
    else:
        normalized = audio

    # Waveform: amplitude plotted against time.
    waveform_path = VOICE_PLOTS_DIR / f"{entry_id}_waveform.png"
    times = np.arange(len(normalized)) / float(sample_rate)
    step = max(1, len(normalized) // 12000)
    fig, ax = plt.subplots(figsize=(10, 2.8))
    ax.plot(times[::step], normalized[::step], linewidth=0.55, color="#3f8177")
    ax.set_title("Audio waveform")
    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Normalized amplitude")
    ax.set_ylim(-1.1, 1.1)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(waveform_path, dpi=130)
    plt.close(fig)

    # STFT: short-time Fourier transform represented as a spectrogram.
    nperseg = min(1024, max(128, 2 ** int(np.floor(np.log2(max(128, min(len(normalized), 1024)))))))
    noverlap = min(nperseg - 1, nperseg // 2)
    frequencies, frame_times, spectrum = stft(
        normalized, fs=sample_rate, window="hann",
        nperseg=nperseg, noverlap=noverlap, boundary=None
    )
    magnitude_db = 20 * np.log10(np.maximum(np.abs(spectrum), 1e-7))
    spectrogram_path = VOICE_PLOTS_DIR / f"{entry_id}_spectrogram.png"
    fig, ax = plt.subplots(figsize=(10, 3.5))
    mesh = ax.pcolormesh(frame_times, frequencies, magnitude_db, shading="auto", cmap="magma")
    ax.set_title("Spectrogram (STFT)")
    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Frequency (Hz)")
    fig.colorbar(mesh, ax=ax, label="Magnitude (dB)")
    fig.tight_layout()
    fig.savefig(spectrogram_path, dpi=130)
    plt.close(fig)
    return duration, sample_rate


@app.route("/voice-journal", methods=["GET", "POST"])
def voice_journal():
    owner_id, is_new = get_owner_id()
    message, message_type, status = None, "success", 200
    if request.method == "POST":
        uploaded = request.files.get("audio_file")
        title = (request.form.get("title") or "My voice note").strip()[:80]
        transcript = (request.form.get("transcript") or "").strip()[:12000]
        if not uploaded or not uploaded.filename:
            message, message_type, status = "Choose or record an audio note first.", "error", 400
        elif not transcript:
            message, message_type, status = "Add or edit the transcript before saving so we can prepare your reflection.", "error", 400
        else:
            entry_id = uuid.uuid4().hex
            audio_name = f"{entry_id}.wav"
            audio_path = VOICE_DIR / audio_name
            try:
                # The browser converts supported recordings/uploads to WAV before sending.
                if not uploaded.filename.lower().endswith(".wav"):
                    raise ValueError("Audio conversion did not complete. Please choose the file again.")
                uploaded.save(audio_path)
                duration, sample_rate = create_audio_visualizations(audio_path, entry_id)
                metadata = {
                    "id": entry_id,
                    "owner": owner_id,
                    "title": title or "My voice note",
                    "audio_file": audio_name,
                    "duration": round(duration, 1),
                    "sample_rate": int(sample_rate),
                    "transcript": transcript,
                    "created_at": datetime.now(timezone.utc).isoformat(),
                }
                (VOICE_DIR / f"{entry_id}.json").write_text(
                    json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
                # Post/Redirect/Get: refreshing the page must not save the note twice.
                response = redirect(url_for("voice_journal", saved=1))
                return with_owner_cookie(response, owner_id, is_new)
            except Exception as exc:
                audio_path.unlink(missing_ok=True)
                (VOICE_PLOTS_DIR / f"{entry_id}_waveform.png").unlink(missing_ok=True)
                (VOICE_PLOTS_DIR / f"{entry_id}_spectrogram.png").unlink(missing_ok=True)
                message, message_type, status = str(exc), "error", 400
    elif request.args.get("saved"):
        message = "Your voice note and reflection were saved successfully."

    html = render_template("voice_journal.html", entries=load_voice_entries(owner_id),
                           message=message, message_type=message_type)
    return with_owner_cookie(make_response(html, status), owner_id, is_new)


def owned_entry_or_404(entry_id):
    """Abort with 404 unless this browser saved the entry (404, not 403, to avoid leaking ids)."""
    owner_id, _ = get_owner_id()
    entry = read_entry(entry_id)
    if entry is None or entry.get("owner") != owner_id:
        abort(404)
    return entry


@app.route("/voice-audio/<entry_id>")
def voice_audio(entry_id):
    owned_entry_or_404(entry_id)
    audio_path = VOICE_DIR / f"{entry_id}.wav"
    if not audio_path.is_file():
        abort(404)
    return send_file(audio_path, mimetype="audio/wav", as_attachment=False)


@app.route("/voice-plot/<entry_id>/<kind>")
def voice_plot(entry_id, kind):
    if kind not in ("waveform", "spectrogram"):
        abort(404)
    owned_entry_or_404(entry_id)
    plot_path = VOICE_PLOTS_DIR / f"{entry_id}_{kind}.png"
    if not plot_path.is_file():
        abort(404)
    return send_file(plot_path, mimetype="image/png", as_attachment=False)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False, use_reloader=False)
