"""Shared test setup: isolate voice-journal storage in a temp folder, then import the app."""
import io
import math
import os
import re
import struct
import sys
import tempfile
import wave
from pathlib import Path

import pytest

# Must be set BEFORE the app module is imported so tests never touch real recordings.
os.environ["MINDEASE_DATA_DIR"] = tempfile.mkdtemp(prefix="mindease_test_")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "website"))

import app as mindease  # noqa: E402


@pytest.fixture()
def client():
    mindease.app.config["TESTING"] = True
    return mindease.app.test_client()


def make_wav(seconds=1.0, rate=16000, freq=440.0):
    """Return an in-memory mono 16-bit WAV (a plain tone, used only as test input)."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        frames = b"".join(
            struct.pack("<h", int(12000 * math.sin(2 * math.pi * freq * i / rate)))
            for i in range(int(seconds * rate)))
        w.writeframes(frames)
    buf.seek(0)
    return buf


def save_note(client, transcript="I felt stressed about exams but a walk helped.", title="Test note",
              seconds=1.0, rate=16000, filename="note.wav"):
    return client.post("/voice-journal", data={
        "title": title, "transcript": transcript,
        "audio_file": (make_wav(seconds, rate), filename)},
        content_type="multipart/form-data")


def entry_id_from(html, route="voice-audio"):
    match = re.search(rf"/{route}/([0-9a-f]{{32}})", html)
    return match.group(1) if match else None
