"""Automated tests for MindEase (run from the repository root with: pytest)."""
import io

import pytest

from conftest import entry_id_from, mindease, save_note

# Answers (numeric codes the dropdowns submit) for a clearly high-stress and a clearly low-stress profile.
HIGH = dict(anxiety_level=21, self_esteem=8, depression=20, sleep_quality=1, academic_performance=1,
            study_load=4, future_career_concerns=5, social_support=1, peer_pressure=4,
            extracurricular_activities=1)
LOW = dict(anxiety_level=5, self_esteem=23, depression=6, sleep_quality=4, academic_performance=4,
           study_load=1, future_career_concerns=1, social_support=3, peer_pressure=1,
           extracurricular_activities=3)


# ---------------------------------------------------------------- stress check-in
def test_model_loads_with_ten_inputs():
    assert mindease.model_package is not None, mindease.model_error
    assert len(mindease.model_package["feature_names"]) == 10


def test_home_page_shows_ten_questions(client):
    html = client.get("/").get_data(as_text=True)
    assert client.get("/").status_code == 200
    assert html.count("<select") == 10
    assert "10 questions" in html and "Your 10 answers" in html


def test_high_and_low_profiles_are_classified(client):
    high = client.post("/", data=HIGH).get_data(as_text=True)
    low = client.post("/", data=LOW).get_data(as_text=True)
    assert "High stress" in high and 'id="results"' in high
    assert "Low stress" in low


def test_result_shows_scores_that_sum_to_100(client):
    html = client.post("/", data=HIGH).get_data(as_text=True)
    import re
    scores = [float(x) for x in re.findall(r"<b>([\d.]+)%</b>", html)]
    assert len(scores) == 3 and abs(sum(scores) - 100) < 0.5


def test_missing_answer_shows_error_not_crash(client):
    data = dict(HIGH)
    del data["sleep_quality"]
    response = client.post("/", data=data)
    assert response.status_code == 200
    assert "Please answer" in response.get_data(as_text=True)


def test_invalid_answer_value_is_rejected(client):
    data = dict(HIGH, anxiety_level=999)
    assert "Please answer" in client.post("/", data=data).get_data(as_text=True)


def test_recommendations_follow_answers():
    keys_high = {r["key"] for r in mindease.get_recommendations(HIGH)}
    assert "sleep" in keys_high and "anxiety" in keys_high


# ---------------------------------------------------------------- transcript analysis
def test_analysis_detects_english_themes():
    result = mindease.analyze_voice_transcript("I am so stressed about my exam and cannot sleep.")
    assert result["themes"] and result["suggestions"] and result["summary"]


def test_analysis_handles_arabic_text():
    result = mindease.analyze_voice_transcript("أنا متوتر جدا بسبب الامتحان ولا أستطيع النوم")
    assert result["summary"] and result["suggestions"]


def test_analysis_handles_neutral_text():
    result = mindease.analyze_voice_transcript("Today I went to the market.")
    assert result["summary"] and result["suggestions"]


# ---------------------------------------------------------------- voice journal
def test_voice_journal_page_loads_empty(client):
    response = client.get("/voice-journal")
    assert response.status_code == 200
    assert "Your journal starts here" in response.get_data(as_text=True)


def test_save_note_redirects_and_shows_entry_with_plots(client):
    response = save_note(client)
    assert response.status_code == 302 and "saved=1" in response.headers["Location"]
    html = client.get("/voice-journal?saved=1").get_data(as_text=True)
    assert "saved successfully" in html and "Test note" in html
    assert "Waveform" in html and "spectrogram" in html.lower()
    entry_id = entry_id_from(html)
    assert entry_id
    audio = client.get(f"/voice-audio/{entry_id}")
    assert audio.status_code == 200 and audio.mimetype == "audio/wav"
    for kind in ("waveform", "spectrogram"):
        plot = client.get(f"/voice-plot/{entry_id}/{kind}")
        assert plot.status_code == 200 and plot.mimetype == "image/png"
        assert plot.data[:8] == b"\x89PNG\r\n\x1a\n"


def test_notes_are_private_to_each_browser(client):
    save_note(client, title="Private diary entry")
    mine = client.get("/voice-journal").get_data(as_text=True)
    entry_id = entry_id_from(mine)
    other = mindease.app.test_client()          # a different visitor (no cookie)
    theirs = other.get("/voice-journal").get_data(as_text=True)
    assert "Private diary entry" not in theirs
    assert other.get(f"/voice-audio/{entry_id}").status_code == 404
    assert other.get(f"/voice-plot/{entry_id}/waveform").status_code == 404


def test_recordings_are_not_served_from_static(client):
    save_note(client)
    entry_id = entry_id_from(client.get("/voice-journal").get_data(as_text=True))
    assert client.get(f"/static/voice_entries/{entry_id}_waveform.png").status_code == 404
    assert client.get(f"/static/voice_entries/{entry_id}.wav").status_code == 404


def test_refresh_does_not_save_twice(client):
    before = len(list(mindease.VOICE_DIR.glob("*.json")))
    save_note(client)
    client.get("/voice-journal?saved=1")
    client.get("/voice-journal?saved=1")
    assert len(list(mindease.VOICE_DIR.glob("*.json"))) == before + 1


def test_transcript_is_required(client):
    response = save_note(client, transcript="   ")
    assert response.status_code == 400
    assert "transcript" in response.get_data(as_text=True).lower()


def test_non_wav_upload_is_rejected_and_cleaned_up(client):
    before = len(list(mindease.VOICE_DIR.glob("*")))
    response = save_note(client, filename="note.mp3")
    assert response.status_code == 400
    assert len(list(mindease.VOICE_DIR.glob("*"))) == before


def test_notes_longer_than_three_minutes_are_rejected(client):
    response = save_note(client, seconds=181, rate=8000)
    assert response.status_code == 400
    assert "3 minutes" in response.get_data(as_text=True)


def test_corrupt_wav_is_rejected(client):
    response = client.post("/voice-journal", data={
        "transcript": "hello", "audio_file": (io.BytesIO(b"not audio"), "x.wav")},
        content_type="multipart/form-data")
    assert response.status_code == 400


def test_transcript_is_html_escaped(client):
    save_note(client, transcript="<script>alert(1)</script>")
    html = client.get("/voice-journal").get_data(as_text=True)
    assert "<script>alert(1)</script>" not in html
    assert "&lt;script&gt;" in html


def test_unknown_plot_kind_and_bad_ids_return_404(client):
    assert client.get("/voice-plot/" + "0" * 32 + "/waveform").status_code == 404
    assert client.get("/voice-plot/" + "0" * 32 + "/other").status_code == 404
    assert client.get("/voice-audio/../../etc/passwd").status_code == 404
