document.addEventListener("DOMContentLoaded", () => {
  const startButton = document.getElementById("record-start");
  const stopButton = document.getElementById("record-stop");
  const status = document.getElementById("record-status");
  const picker = document.getElementById("audio-picker");
  const convertedInput = document.getElementById("converted-audio");
  const saveButton = document.getElementById("save-voice");
  const form = document.getElementById("voice-upload-form");
  const titleInput = document.getElementById("voice-title");
  const submittedTitle = document.getElementById("submitted-title");
  const preview = document.getElementById("recording-preview");
  const fileStatus = document.getElementById("file-status");
  const transcriptBox = document.getElementById("voice-transcript");
  const languagePicker = document.getElementById("speech-language");
  if (!startButton || !stopButton || !picker || !form) return;

  let recorder = null;
  let stream = null;
  let chunks = [];
  let speechRecognition = null;
  let finalTranscript = "";

  function setReady(file) {
    const transfer = new DataTransfer();
    transfer.items.add(file);
    convertedInput.files = transfer.files;
    saveButton.disabled = false;
    fileStatus.textContent = `Ready to save: ${file.name}`;
  }

  function wavBlobFromBuffer(buffer) {
    const sampleRate = 16000;
    const source = buffer.getChannelData(0);
    const ratio = buffer.sampleRate / sampleRate;
    const length = Math.max(1, Math.floor(source.length / ratio));
    const samples = new Float32Array(length);
    for (let i = 0; i < length; i++) {
      const position = i * ratio;
      const left = Math.floor(position);
      const right = Math.min(left + 1, source.length - 1);
      const fraction = position - left;
      samples[i] = source[left] * (1 - fraction) + source[right] * fraction;
    }
    const bytes = new ArrayBuffer(44 + samples.length * 2);
    const view = new DataView(bytes);
    const write = (offset, value) => { for (let i = 0; i < value.length; i++) view.setUint8(offset + i, value.charCodeAt(i)); };
    write(0, "RIFF"); view.setUint32(4, 36 + samples.length * 2, true); write(8, "WAVE");
    write(12, "fmt "); view.setUint32(16, 16, true); view.setUint16(20, 1, true);
    view.setUint16(22, 1, true); view.setUint32(24, sampleRate, true);
    view.setUint32(28, sampleRate * 2, true); view.setUint16(32, 2, true);
    view.setUint16(34, 16, true); write(36, "data"); view.setUint32(40, samples.length * 2, true);
    let offset = 44;
    for (const sample of samples) {
      const clipped = Math.max(-1, Math.min(1, sample));
      view.setInt16(offset, clipped < 0 ? clipped * 32768 : clipped * 32767, true);
      offset += 2;
    }
    return new Blob([bytes], { type: "audio/wav" });
  }

  async function convertToWav(blob, name) {
    const AudioContextClass = window.AudioContext || window.webkitAudioContext;
    if (!AudioContextClass) throw new Error("This browser does not support audio conversion. Try a recent Chrome or Edge browser.");
    const context = new AudioContextClass();
    try {
      const decoded = await context.decodeAudioData(await blob.arrayBuffer());
      if (decoded.duration > 180) throw new Error("Please choose a voice note that is 3 minutes or less.");
      const wav = wavBlobFromBuffer(decoded);
      const file = new File([wav], `${name.replace(/[^a-z0-9_-]/gi, "_") || "voice_note"}.wav`, { type: "audio/wav" });
      preview.src = URL.createObjectURL(wav);
      preview.hidden = false;
      setReady(file);
    } finally {
      await context.close();
    }
  }

  startButton.addEventListener("click", async () => {
    try {
      if (!navigator.mediaDevices?.getUserMedia || !window.MediaRecorder) throw new Error("Audio recording is not supported in this browser. You can upload an audio file instead.");
      stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      chunks = [];
      recorder = new MediaRecorder(stream);
      recorder.addEventListener("dataavailable", event => { if (event.data.size) chunks.push(event.data); });
      recorder.addEventListener("stop", async () => {
        stream.getTracks().forEach(track => track.stop());
        stream = null;
        try {
          const blob = new Blob(chunks, { type: recorder.mimeType || "audio/webm" });
          await convertToWav(blob, titleInput.value || "voice_note");
          status.textContent = "Recording ready — listen before saving if you like.";
          status.classList.remove("recording");
        } catch (error) {
          fileStatus.textContent = error.message;
        }
      });
      recorder.start();
      finalTranscript = transcriptBox.value.trim();
      const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
      if (SpeechRecognition) {
        speechRecognition = new SpeechRecognition();
        speechRecognition.lang = languagePicker.value;
        speechRecognition.continuous = true;
        speechRecognition.interimResults = true;
        speechRecognition.onresult = event => {
          let interim = "";
          for (let i = event.resultIndex; i < event.results.length; i++) {
            const piece = event.results[i][0].transcript;
            if (event.results[i].isFinal) finalTranscript += (finalTranscript ? " " : "") + piece;
            else interim += piece;
          }
          transcriptBox.value = [finalTranscript, interim].filter(Boolean).join(" ");
        };
        speechRecognition.onerror = event => {
          if (event.error !== "no-speech" && event.error !== "aborted") {
            fileStatus.textContent = "Automatic transcription stopped. You can type or edit your words in the transcript box.";
          }
        };
        try { speechRecognition.start(); } catch (_) { /* Recording can continue; manual transcript remains available. */ }
      } else {
        fileStatus.textContent = "Automatic transcription is not supported in this browser. Type your words in the transcript box after recording.";
      }
      startButton.disabled = true;
      stopButton.disabled = false;
      status.textContent = "Recording… speak freely";
      status.classList.add("recording");
      fileStatus.textContent = "Recording in progress…";
    } catch (error) {
      status.textContent = error.message;
      status.classList.remove("recording");
    }
  });

  stopButton.addEventListener("click", () => {
    if (speechRecognition) {
      try { speechRecognition.stop(); } catch (_) { /* Already stopped. */ }
      speechRecognition = null;
    }
    if (recorder && recorder.state !== "inactive") recorder.stop();
    startButton.disabled = false;
    stopButton.disabled = true;
  });

  picker.addEventListener("change", async () => {
    const file = picker.files?.[0];
    if (!file) return;
    saveButton.disabled = true;
    fileStatus.textContent = "Preparing audio for analysis…";
    try {
      await convertToWav(file, file.name.replace(/\.[^.]+$/, ""));
      status.textContent = "Audio file ready to save.";
    } catch (error) {
      fileStatus.textContent = error.message;
    }
  });

  form.addEventListener("submit", event => {
    if (!convertedInput.files?.length) {
      event.preventDefault();
      fileStatus.textContent = "Please record or choose an audio file first.";
      return;
    }
    submittedTitle.value = titleInput.value.trim() || "My voice note";
    if (!transcriptBox.value.trim()) {
      event.preventDefault();
      fileStatus.textContent = "Add a transcript so MindEase can prepare your reflection and suggestions.";
      saveButton.disabled = false;
      return;
    }
    saveButton.disabled = true;
    saveButton.innerHTML = 'Saving your voice note <span>…</span>';
  });
});
