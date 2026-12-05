
import io
from pathlib import Path
import subprocess
import tempfile
import imageio_ffmpeg
import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import webrtcvad
except ImportError:
    webrtcvad = None


# =====================================================
# CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="AI-Powered Fake Human Voice Detector",
    page_icon="🎙️",
    layout="centered"
)

SAMPLE_RATE = 16000
DURATION = 3
N_MELS = 64
HOP_LENGTH = 256
N_FFT = 1024

MIN_RECORDING_SECONDS = 2.0
MIN_VOICED_SECONDS = 0.8

MODEL_PATH = Path(__file__).parent / "voice_cnn.pth"


# =====================================================
# MODEL ARCHITECTURE
# =====================================================

class VoiceCNN(nn.Module):

    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten()
        )

        self.classifier = nn.Sequential(
            nn.Linear(32 * 4 * 4, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 2)
        )

    def forward(self, x):
        return self.classifier(self.features(x))


# =====================================================
# LOAD TRAINED MODEL
# =====================================================

@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    checkpoint = torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=True
    )

    model = VoiceCNN()
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print("\n========== MODEL VERIFICATION ==========")
    print("MODEL PATH:", MODEL_PATH.resolve())
    print(
        "MODEL SIZE:",
        round(MODEL_PATH.stat().st_size / 1024, 2),
        "KB"
    )
    print("MODEL LABELS:", checkpoint.get("labels"))
    print("SAMPLE RATE:", checkpoint.get("sample_rate"))
    print("DURATION:", checkpoint.get("duration"))
    print("N_MELS:", checkpoint.get("n_mels"))
    print("STATUS: MODEL LOADED SUCCESSFULLY")
    print("========================================\n")

    return model


# =====================================================
# AUDIO DECODING
# =====================================================




def decode_audio(audio_bytes):
    """Decode audio using the earlier librosa path first, with FFmpeg fallback.

    The previous microphone-working version used librosa.load(BytesIO(...)).
    Keep that exact path as the first choice so microphone recordings retain
    their earlier decoding/resampling behaviour. Use FFmpeg only when librosa
    cannot decode the supplied file (for example, some M4A/OGG files).
    """
    if not audio_bytes:
        raise ValueError("Audio file is empty.")

    decode_errors = []

    # 1) Preserve the earlier working decoder for microphone and supported files.
    try:
        audio, _ = librosa.load(
            io.BytesIO(audio_bytes),
            sr=SAMPLE_RATE,
            mono=True
        )
        audio = np.asarray(audio, dtype=np.float32)

        if audio.size > 0 and np.all(np.isfinite(audio)):
            peak = float(np.max(np.abs(audio)))
            if peak >= 1e-5:
                return audio
            decode_errors.append("librosa decoded silence or near-silence")
        else:
            decode_errors.append("librosa returned empty or invalid audio")

    except Exception as error:
        decode_errors.append(f"librosa: {error}")

    # 2) Fallback for formats that librosa cannot decode from BytesIO.
    temp_path = None
    try:
        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()

        with tempfile.NamedTemporaryFile(delete=False, suffix=".audio") as temp_file:
            temp_file.write(audio_bytes)
            temp_path = temp_file.name

        command = [
            ffmpeg_exe,
            "-hide_banner",
            "-loglevel", "error",
            "-i", temp_path,
            "-map", "0:a:0",
            "-vn",
            "-f", "f32le",
            "-acodec", "pcm_f32le",
            "-ac", "1",
            "-ar", str(SAMPLE_RATE),
            "pipe:1"
        ]

        result = subprocess.run(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=60
        )

        if result.returncode != 0:
            detail = result.stderr.decode("utf-8", errors="replace")
            raise ValueError(detail or "FFmpeg could not decode this audio.")

        audio = np.frombuffer(result.stdout, dtype="<f4").copy()

        if audio.size == 0:
            raise ValueError("FFmpeg returned no audio samples.")
        if not np.all(np.isfinite(audio)):
            raise ValueError("Decoded audio contains invalid values.")
        if float(np.max(np.abs(audio))) < 1e-5:
            raise ValueError("Recording is silent or too quiet.")

        return audio.astype(np.float32)

    except Exception as error:
        decode_errors.append(f"FFmpeg: {error}")
        raise ValueError("Audio decoding failed. " + " | ".join(decode_errors))

    finally:
        if temp_path and Path(temp_path).exists():
            Path(temp_path).unlink()


# =====================================================
# SPEECH DETECTION
# =====================================================

def get_vad_frames(audio):

    if webrtcvad is None:
        raise RuntimeError(
            "Install webrtcvad and restart the application."
        )

    vad = webrtcvad.Vad(2)

    frame_length = int(SAMPLE_RATE * 0.03)

    usable_length = (
        len(audio) // frame_length
    ) * frame_length

    if usable_length == 0:
        return np.zeros(0, dtype=bool), frame_length

    usable_audio = audio[:usable_length]

    pcm = np.clip(
        usable_audio * 32767,
        -32768,
        32767
    ).astype("<i2").tobytes()

    frame_bytes = frame_length * 2
    total_frames = len(pcm) // frame_bytes

    decisions = []

    for i in range(total_frames):

        frame = pcm[
            i * frame_bytes:(i + 1) * frame_bytes
        ]

        try:
            decisions.append(
                vad.is_speech(frame, SAMPLE_RATE)
            )
        except Exception:
            decisions.append(False)

    return np.asarray(decisions, dtype=bool), frame_length


def speech_activity_ratio(audio):

    frames, _ = get_vad_frames(audio)

    if frames.size == 0:
        return 0.0

    return float(np.mean(frames))


def trim_outer_silence(audio, voiced_frames, frame_length):

    if voiced_frames.size == 0 or not np.any(voiced_frames):
        return audio

    voiced_indices = np.flatnonzero(voiced_frames)

    padding = int(0.30 * SAMPLE_RATE)

    first_sample = max(
        0,
        int(voiced_indices[0] * frame_length) - padding
    )

    last_sample = min(
        len(audio),
        int((voiced_indices[-1] + 1) * frame_length) + padding
    )

    if last_sample <= first_sample:
        return audio

    return audio[first_sample:last_sample]


# =====================================================
# MICROPHONE PAUSE COMPRESSION
# =====================================================


# =====================================================
# FEATURE EXTRACTION
# =====================================================

def extract_feature(audio_segment):

    target_length = SAMPLE_RATE * DURATION

    if len(audio_segment) < target_length:

        audio_segment = np.pad(
            audio_segment,
            (0, target_length - len(audio_segment))
        )

    else:
        audio_segment = audio_segment[:target_length]

    mel = librosa.feature.melspectrogram(
        y=audio_segment,
        sr=SAMPLE_RATE,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS
    )

    mel_db = librosa.power_to_db(
        mel,
        ref=np.max
    )

    mel_db = (
        mel_db - mel_db.mean()
    ) / (mel_db.std() + 1e-6)

    return mel_db.astype(np.float32)


# =====================================================
# CNN PREDICTION
# =====================================================

def predict_chunk(model, chunk):

    mel_db = extract_feature(chunk)

    tensor = torch.from_numpy(
        mel_db
    ).unsqueeze(0).unsqueeze(0)

    with torch.no_grad():

        logits = model(tensor)

        probabilities = torch.softmax(
            logits,
            dim=1
        )[0].cpu().numpy()

    return probabilities


# =====================================================
# UPLOADED AUDIO ANALYSIS
# Separate pipeline: no internal pause compression
# =====================================================

def analyze_uploaded_audio(model, audio):

    chunk_length = SAMPLE_RATE * DURATION

    probabilities = []
    speech_ratios = []
    analyzed_segments = []

    for start in range(0, len(audio), chunk_length):

        chunk = audio[start:start + chunk_length]

        if len(chunk) < int(SAMPLE_RATE * 0.5):
            continue

        ratio = speech_activity_ratio(chunk)

        speech_ratios.append(ratio)

        if ratio < 0.10:
            continue

        probs = predict_chunk(model, chunk)

        probabilities.append(probs)
        analyzed_segments.append(chunk)

    if not probabilities:
        return None, speech_ratios, [], []

    final_probabilities = np.mean(
        np.stack(probabilities),
        axis=0
    )

    return (
        final_probabilities,
        speech_ratios,
        analyzed_segments,
        probabilities
    )


# =====================================================
# MICROPHONE AUDIO ANALYSIS
# Uses pause compression
# =====================================================


# =====================================================
# MICROPHONE AUDIO ANALYSIS
# Exact working microphone processing logic
# =====================================================

def analyze_microphone_audio(model, audio):

    voiced_frames, frame_length = get_vad_frames(audio)

    if voiced_frames.size == 0 or not np.any(voiced_frames):
        return None, [], 0.0, [], []

    voiced_seconds = float(
        np.count_nonzero(voiced_frames) * 0.03
    )

    if voiced_seconds < MIN_VOICED_SECONDS:
        return None, [], voiced_seconds, [], []

    # Remove silence only from the beginning and end.
    # Internal pauses are kept exactly as in the working version.
    trimmed_audio = trim_outer_silence(
        audio,
        voiced_frames,
        frame_length
    )

    chunk_length = SAMPLE_RATE * DURATION

    hop_length = int(chunk_length * 0.5)

    probabilities = []
    speech_ratios = []
    analyzed_segments = []

    if len(trimmed_audio) <= chunk_length:

        starts = [0]

    else:

        starts = list(
            range(
                0,
                len(trimmed_audio) - chunk_length + 1,
                hop_length
            )
        )

        final_start = len(trimmed_audio) - chunk_length

        if starts[-1] != final_start:
            starts.append(final_start)

    for start in starts:

        chunk = trimmed_audio[
            start:start + chunk_length
        ]

        ratio = speech_activity_ratio(chunk)

        speech_ratios.append(ratio)

        if ratio < 0.10:
            continue

        probs = predict_chunk(model, chunk)

        probabilities.append(probs)
        analyzed_segments.append(chunk)

    if not probabilities:
        return None, speech_ratios, voiced_seconds, [], []

    final_probabilities = np.mean(
        np.stack(probabilities),
        axis=0
    )

    return (
        final_probabilities,
        speech_ratios,
        voiced_seconds,
        analyzed_segments,
        probabilities
    )


# =====================================================
# COMMON AUDIO ANALYSIS
# =====================================================

def analyze_audio(model, audio, input_mode):

    if input_mode == "Upload audio file":

        probabilities, ratios, segments, segment_probs = (
            analyze_uploaded_audio(model, audio)
        )

        return (
            probabilities,
            ratios,
            None,
            segments,
            segment_probs
        )

    return analyze_microphone_audio(model, audio)


# =====================================================
# PREDICTION STABILITY TEST
# =====================================================

def create_test_conditions(audio):

    rng = np.random.default_rng(42)

    # 1. Original audio
    original_audio = audio.copy()

    # 2. Mild background noise
    audio_rms = float(
        np.sqrt(np.mean(audio ** 2))
    )

    noise_rms = audio_rms * 0.0316

    noise = rng.normal(
        0,
        noise_rms,
        size=len(audio)
    ).astype(np.float32)

    noisy_audio = np.clip(
        audio + noise,
        -1.0,
        1.0
    ).astype(np.float32)

    # 3. Reduced volume
    low_volume_audio = (
        audio * 0.70
    ).astype(np.float32)

    # 4. Slightly slower speech
    slower_audio = librosa.effects.time_stretch(
        y=audio,
        rate=0.95
    ).astype(np.float32)

    return [
        ("Original audio", original_audio),
        ("Background noise", noisy_audio),
        ("Reduced volume (-30%)", low_volume_audio),
        ("Slower speech (-5%)", slower_audio)
    ]


def run_stability_test(model, audio, input_mode):

    conditions = create_test_conditions(audio)

    results = []

    for condition_name, condition_audio in conditions:

        try:

            if (
                len(condition_audio) / SAMPLE_RATE
                <= MIN_RECORDING_SECONDS
            ):

                results.append({
                    "Condition": condition_name,
                    "Prediction": "Uncertain",
                    "Human": None,
                    "Spoof": None,
                    "Reason": "Recording too short"
                })

                continue

            probs, _, _, _, _ = analyze_audio(
                model,
                condition_audio,
                input_mode
            )

            if probs is None:

                results.append({
                    "Condition": condition_name,
                    "Prediction": "Uncertain",
                    "Human": None,
                    "Spoof": None,
                    "Reason": "Insufficient speech"
                })

                continue

            human = float(probs[0])
            spoof = float(probs[1])

            confidence = max(human, spoof)
            gap = abs(human - spoof)

            if confidence < 0.60 or gap < 0.15:

                prediction = "Uncertain"
                reason = "Low confidence or close class scores"

            elif np.argmax(probs) == 0:

                prediction = "Human"
                reason = "Clearer Human score"

            else:

                prediction = "Spoof"
                reason = "Clearer Spoof score"

            results.append({
                "Condition": condition_name,
                "Prediction": prediction,
                "Human": human,
                "Spoof": spoof,
                "Reason": reason
            })

        except Exception as error:

            results.append({
                "Condition": condition_name,
                "Prediction": "Error",
                "Human": None,
                "Spoof": None,
                "Reason": str(error)
            })

    return results


def calculate_stability(results):

    valid_predictions = [
        r["Prediction"]
        for r in results
        if r["Prediction"] in ["Human", "Spoof"]
    ]

    if len(valid_predictions) < 2:
        return None

    counts = {
        "Human": valid_predictions.count("Human"),
        "Spoof": valid_predictions.count("Spoof")
    }

    agreement = (
        max(counts.values()) / len(valid_predictions)
    ) * 100

    if len(set(valid_predictions)) == 1:
        status = "Stable"

    elif agreement >= 75:
        status = "Moderately Stable"

    else:
        status = "Unstable"

    return {
        "agreement": agreement,
        "status": status,
        "valid": len(valid_predictions),
        "total": len(results)
    }


# =====================================================
# EXPLAINABLE AI - CLASS-SPECIFIC GRAD-CAM
# =====================================================

def generate_gradcam(model, audio_segment):

    mel_db = extract_feature(audio_segment)

    tensor = torch.from_numpy(
        mel_db
    ).unsqueeze(0).unsqueeze(0)

    model.zero_grad(set_to_none=True)

    activation = None
    x = tensor

    with torch.enable_grad():

        for index, layer in enumerate(model.features):

            x = layer(x)

            if index == 4:

                activation = x
                activation.retain_grad()

        logits = model.classifier(x)

        probabilities = torch.softmax(
            logits.detach(),
            dim=1
        )[0].cpu().numpy()

        class_heatmaps = {}

        for class_index in [0, 1]:

            model.zero_grad(set_to_none=True)

            if activation.grad is not None:
                activation.grad.zero_()

            logits[0, class_index].backward(
                retain_graph=(class_index == 0)
            )

            gradients = activation.grad

            weights = gradients.mean(
                dim=(2, 3),
                keepdim=True
            )

            cam = torch.sum(
                weights * activation,
                dim=1,
                keepdim=True
            )

            cam = F.relu(cam)

            cam = F.interpolate(
                cam,
                size=mel_db.shape,
                mode="bilinear",
                align_corners=False
            )

            cam = cam[0, 0].detach().cpu().numpy()

            cam_min = cam.min()
            cam_max = cam.max()

            if cam_max > cam_min:

                cam = (
                    cam - cam_min
                ) / (
                    cam_max - cam_min
                )

            else:

                cam = np.zeros_like(cam)

            class_heatmaps[class_index] = cam

    return mel_db, class_heatmaps, probabilities


# =====================================================
# UNCERTAINTY EXPLANATION
# =====================================================

def get_uncertainty_reasons(
    probabilities,
    full_duration,
    voiced_seconds,
    stability
):

    reasons = []

    if full_duration <= MIN_RECORDING_SECONDS:

        reasons.append(
            "Recording duration is too short."
        )

    if probabilities is None:

        reasons.append(
            "The application could not detect enough speech "
            "for a prediction."
        )

        if voiced_seconds is not None:

            if voiced_seconds < MIN_VOICED_SECONDS:

                reasons.append(
                    "Estimated speech activity is below "
                    "the minimum required duration."
                )

        return reasons

    human = float(probabilities[0])
    spoof = float(probabilities[1])

    confidence = max(human, spoof)
    gap = abs(human - spoof)

    if confidence < 0.60:

        reasons.append(
            f"Highest class score is only {confidence * 100:.1f}%, "
            "below the 60% threshold."
        )

    if gap < 0.15:

        reasons.append(
            f"Human and Spoof scores differ by only "
            f"{gap * 100:.1f} percentage points."
        )

    if stability is not None:

        if stability["status"] == "Unstable":

            reasons.append(
                "The prediction changed across different "
                "audio conditions."
            )

        elif stability["status"] == "Moderately Stable":

            reasons.append(
                "Some audio conditions produced a different "
                "prediction."
            )

    return reasons


# =====================================================
# MAIN INTERFACE
# =====================================================

st.title("🎙️ AI-Powered Fake Human Voice Detector")

st.write(
    "Analyze a voice recording to estimate whether "
    "it resembles genuine or spoofed speech."
)

if webrtcvad is None:

    st.warning(
        "Speech detection is not installed. "
        "Install webrtcvad and restart the app."
    )


input_mode = st.radio(
    "Choose audio input",
    ["Upload audio file", "Record with microphone"],
    horizontal=True
)

audio_bytes = None
audio_name = None

if input_mode == "Upload audio file":

    uploaded_file = st.file_uploader(
        "Choose an audio file",
        type=["wav", "mp3", "flac", "ogg", "m4a"]
    )

    if uploaded_file is not None:

        audio_bytes = uploaded_file.getvalue()
        audio_name = uploaded_file.name

        st.audio(audio_bytes)

else:

    recorded_audio = st.audio_input(
        "Record your voice"
    )

    if recorded_audio is not None:

        audio_bytes = recorded_audio.getvalue()
        audio_name = "Microphone recording"

        st.audio(audio_bytes)


# =====================================================
# ANALYSIS
# =====================================================

if audio_bytes is not None:

    st.caption(f"Selected input: {audio_name}")

    if st.button("🔍 Analyze Voice", type="primary"):

        try:

            if webrtcvad is None:

                st.error(
                    "Speech detection is required. "
                    "Install requirements.txt and restart."
                )

                st.stop()

            with st.spinner("Analyzing voice..."):

                model = load_model()

                audio = decode_audio(audio_bytes)

                full_duration = len(audio) / SAMPLE_RATE

                probabilities = None
                speech_ratios = []
                voiced_seconds = None
                analyzed_segments = []
                segment_probabilities = []

                if full_duration > MIN_RECORDING_SECONDS:

                    (
                        probabilities,
                        speech_ratios,
                        voiced_seconds,
                        analyzed_segments,
                        segment_probabilities
                    ) = analyze_audio(
                        model,
                        audio,
                        input_mode
                    )

            st.subheader("Analysis Result")

            st.write(
                f"Recording duration: **{full_duration:.2f} seconds**"
            )

            st.write(
                f"Audio input: **{audio_name}**"
            )

            if full_duration <= MIN_RECORDING_SECONDS:

                st.warning(
                    "Uncertain result — recording is too short. "
                    "Please provide more than 2 seconds of clear speech."
                )

                st.stop()

            if probabilities is None:

                st.warning(
                    "Insufficient speech detected. Please record "
                    "clear speech again. No Human/Spoof prediction "
                    "was made."
                )

                reasons = get_uncertainty_reasons(
                    probabilities,
                    full_duration,
                    voiced_seconds,
                    None
                )

                st.write("### Why is the result uncertain?")

                for reason in reasons:
                    st.write(f"- {reason}")

                st.stop()

            human_prob = float(probabilities[0])
            spoof_prob = float(probabilities[1])

            predicted_class = int(
                np.argmax(probabilities)
            )

            confidence = max(
                human_prob,
                spoof_prob
            )

            confidence_gap = abs(
                human_prob - spoof_prob
            )

            is_uncertain = (
                confidence < 0.60
                or confidence_gap < 0.15
            )

            # ---------------- RESULT ----------------

            if is_uncertain:

                st.warning("Prediction: Uncertain")

            elif predicted_class == 0:

                st.success(
                    "Prediction: Human / Bona fide-like"
                )

            else:

                st.warning(
                    "Prediction: Spoof-like / Potentially fake"
                )

            st.metric(
                "Highest class score",
                f"{confidence * 100:.1f}%"
            )

            st.progress(confidence)

            # ---------------- CLASS SCORES ----------------

            st.write("### Class Scores")

            col1, col2 = st.columns(2)

            with col1:

                st.metric(
                    "Human",
                    f"{human_prob * 100:.1f}%"
                )

            with col2:

                st.metric(
                    "AI / Spoof",
                    f"{spoof_prob * 100:.1f}%"
                )

            # ---------------- SPEECH ACTIVITY ----------------

            st.write("### Speech Activity")

            if voiced_seconds is not None:

                st.write(
                    f"Estimated speech-like activity: "
                    f"**{voiced_seconds:.2f} seconds**"
                )

            active_windows = len([
                r for r in speech_ratios
                if r >= 0.10
            ])

            st.write(
                f"Speech-active windows analyzed: "
                f"**{active_windows}**"
            )

            st.write(
                f"Total windows checked: **{len(speech_ratios)}**"
            )

            # =================================================
            # PREDICTION STABILITY TEST
            # =================================================

            st.divider()

            st.subheader("📊 Prediction Stability Test")

            st.write(
                "The same recording is tested under different "
                "audio conditions to evaluate prediction consistency."
            )

            with st.spinner(
                "Testing different audio conditions..."
            ):

                stability_results = run_stability_test(
                    model,
                    audio,
                    input_mode
                )

            stability = calculate_stability(
                stability_results
            )

            rows = []

            for result in stability_results:

                rows.append({
                    "Audio Condition": result["Condition"],
                    "Prediction": result["Prediction"],
                    "Human Score": (
                        f"{result['Human'] * 100:.1f}%"
                        if result["Human"] is not None
                        else "-"
                    ),
                    "Spoof Score": (
                        f"{result['Spoof'] * 100:.1f}%"
                        if result["Spoof"] is not None
                        else "-"
                    ),
                    "Details": result["Reason"]
                })

            st.dataframe(
                rows,
                use_container_width=True,
                hide_index=True
            )

            if stability is not None:

                st.metric(
                    "Prediction Agreement",
                    f"{stability['agreement']:.1f}%"
                )

                st.write(
                    f"Valid predictions: "
                    f"**{stability['valid']} / {stability['total']}**"
                )

                if stability["status"] == "Stable":

                    st.success(
                        "Stability Status: Stable"
                    )

                elif stability["status"] == "Moderately Stable":

                    st.warning(
                        "Stability Status: Moderately Stable"
                    )

                else:

                    st.error(
                        "Stability Status: Unstable"
                    )

            else:

                st.info(
                    "Not enough valid predictions to calculate "
                    "stability agreement."
                )

            st.caption(
                "Tests include original audio, mild background noise, "
                "30% reduced volume, and slightly slower speech."
            )

            # =================================================
            # WHY UNCERTAIN?
            # =================================================

            if is_uncertain:

                st.divider()

                st.subheader(
                    "❓ Why is the result uncertain?"
                )

                reasons = get_uncertainty_reasons(
                    probabilities,
                    full_duration,
                    voiced_seconds,
                    stability
                )

                for reason in reasons:
                    st.write(f"- {reason}")

                st.info(
                    "Try recording a longer sample with clear speech "
                    "and less background noise."
                )

            # =================================================
            # EXPLAINABLE AI - GRAD-CAM
            # =================================================

            st.divider()

            st.subheader(
                "🧠 Explainable AI (Grad-CAM)"
            )

            st.write(
                "Compare the spectrogram regions that influence "
                "the Human and AI/Spoof class scores."
            )

            if analyzed_segments:

                try:

                    mel_db, heatmaps, cam_probabilities = (
                        generate_gradcam(
                            model,
                            analyzed_segments[0]
                        )
                    )

                    st.write("#### Original Mel-Spectrogram")

                    fig, ax = plt.subplots(
                        figsize=(10, 4)
                    )

                    original_image = librosa.display.specshow(
                        mel_db,
                        sr=SAMPLE_RATE,
                        hop_length=HOP_LENGTH,
                        x_axis="time",
                        y_axis="mel",
                        ax=ax
                    )

                    ax.set_title(
                        "Audio Frequency and Time Representation"
                    )

                    fig.colorbar(
                        original_image,
                        ax=ax,
                        format="%+2.0f"
                    )

                    st.pyplot(fig)
                    plt.close(fig)

                    # HUMAN CLASS EXPLANATION

                    st.write("#### Human Class Explanation")

                    st.write(
                        f"Human class score: "
                        f"**{cam_probabilities[0] * 100:.1f}%**"
                    )

                    fig, ax = plt.subplots(
                        figsize=(10, 4)
                    )

                    human_image = ax.imshow(
                        heatmaps[0],
                        origin="lower",
                        aspect="auto",
                        cmap="jet",
                        vmin=0,
                        vmax=1
                    )

                    ax.set_title(
                        "Grad-CAM: Human Class"
                    )

                    ax.set_xlabel("Time Frames")
                    ax.set_ylabel("Mel Frequency Bins")

                    fig.colorbar(
                        human_image,
                        ax=ax,
                        label="Relative Importance"
                    )

                    st.pyplot(fig)
                    plt.close(fig)

                    # SPOOF CLASS EXPLANATION

                    st.write("#### AI / Spoof Class Explanation")

                    st.write(
                        f"Spoof class score: "
                        f"**{cam_probabilities[1] * 100:.1f}%**"
                    )

                    fig, ax = plt.subplots(
                        figsize=(10, 4)
                    )

                    spoof_image = ax.imshow(
                        heatmaps[1],
                        origin="lower",
                        aspect="auto",
                        cmap="jet",
                        vmin=0,
                        vmax=1
                    )

                    ax.set_title(
                        "Grad-CAM: AI / Spoof Class"
                    )

                    ax.set_xlabel("Time Frames")
                    ax.set_ylabel("Mel Frequency Bins")

                    fig.colorbar(
                        spoof_image,
                        ax=ax,
                        label="Relative Importance"
                    )

                    st.pyplot(fig)
                    plt.close(fig)

                    # AUTOMATIC INTERPRETATION

                    st.write(
                        "#### Model Explanation Summary"
                    )

                    if cam_probabilities[0] > cam_probabilities[1]:

                        st.success(
                            "The Human class received the higher "
                            "score for this analyzed segment."
                        )

                    elif cam_probabilities[1] > cam_probabilities[0]:

                        st.warning(
                            "The AI / Spoof class received the higher "
                            "score for this analyzed segment."
                        )

                    else:

                        st.info(
                            "Both classes received equal scores "
                            "for this analyzed segment."
                        )

                    human_strength = float(
                        np.mean(heatmaps[0])
                    )

                    spoof_strength = float(
                        np.mean(heatmaps[1])
                    )

                    st.write(
                        f"Human heatmap average intensity: "
                        f"**{human_strength:.3f}**"
                    )

                    st.write(
                        f"Spoof heatmap average intensity: "
                        f"**{spoof_strength:.3f}**"
                    )

                    st.caption(
                        "Brighter regions show relatively stronger "
                        "Grad-CAM importance for the selected class. "
                        "The heatmaps are normalized separately, so "
                        "their brightness should not be compared as "
                        "absolute evidence."
                    )

                except Exception as cam_error:

                    st.warning(
                        f"Grad-CAM visualization unavailable: "
                        f"{cam_error}"
                    )

            else:

                st.info(
                    "No analyzed audio segment is available "
                    "for Grad-CAM."
                )

        except Exception as error:

            st.error(
                f"Analysis failed: {error}"
            )
