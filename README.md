# Blind Assistant Pipeline (Real-Time, Local)

A local, real-time voice assistant pipeline designed to help visually impaired users. It processes Arabic spoken commands (including Levantine/Jordanian dialects) and integrates them with computer vision outputs to generate fast, safe, and natural spoken responses.

---

## Pipeline Architecture

```text
[Microphone] 
   │
   ▼
1. Audio Capture & Preprocessing (Silero VAD + StreamResampler + High-Pass Filter)
   │
   ▼
2. Speech-to-Text (Faster-Whisper — Two-Pass Decoding)
   │
   ▼
3. Text Normalization & Emergency Detection (Arabic Normalizer + Emergency Fast-Path Regex)
   │
   ▼
4. Intent & Entity Recognition (Cue Rules + Frozen E5 Encoder + Calibrated SVM)
   │
   ▼
5. Hybrid Decision & Response Layer (Hybrid Responder):
   ├──► Deterministic Path (Rule Engine): < 1ms (Emergencies, Safety Guards, Vision Queries, Hazard Monitor)
   └──► Generative Path (Small LLM): General conversation only (grounded strictly in scene facts)
   │
   ▼
[TTS-Ready Arabic Output]
```

---

## Project Components & Technologies

### 1. `stt-model.py` (Audio Processing, STT & NLU Layer)
Handles continuous audio capture, Arabic speech transcription, and intent classification while minimizing latency and ASR hallucinations.

* **Audio Capture & Preprocessing:**
  * `sounddevice`: Captures real-time microphone audio using separate threads and queues (`raw_q`, `utt_q`) so listening never blocks during inference.
  * `scipy.signal` & `numpy`: Applies a high-pass filter, RMS volume normalization, and streaming sample-rate conversion to 16kHz (`StreamResampler`).
  * `Silero VAD` (`torch`): Detects voice activity and segments utterances accurately without sending silence to the transcription model.
* **Speech-to-Text (STT):**
  * `Faster-Whisper`: Transcribes Arabic speech locally.
* **Natural Language Understanding (NLU):**
  * **Arabic Normalization & ASR Correction:** Standardizes Arabic characters (Alef, Teh Marbuta, Yeh) and fixes common Whisper transcription errors (`AsrFixes`).
  * **Emergency Fast-Path (`EmergencyFastPath`):** Context-bounded Regex matching that intercepts critical safety commands (e.g., `"قف"`, `"سيارة جاية"`) in sub-millisecond time.
  * **Entity Extraction & Cue Rules (`EntityExtractor`, `CueIntentRules`):** Extracts object names (chair, door, car, etc.) and matches dialectal keyword cues for immediate intent resolution.
  * **Machine Learning (`Frozen Sentence-Encoder + SVM`):** Uses a frozen `intfloat/multilingual-e5-base` encoder as a feature extractor paired with a probability-calibrated `SVC` classifier (`scikit-learn`). Applies rejection gates (Probability, Margin, and Cosine Similarity) to prevent false-positive command execution.

---

### 2. `hybrid_responder.py` (Decision & Response Generation Layer)
Acts as the final layer combining speech intents (`IntentResult`) with computer vision detections (`VisionResult`) to produce concise, mobile-friendly Arabic responses.

* **Stage A: Deterministic Rule Engine (`RuleEngine`) — Latency `< 1ms`**
  * Uses pure logic without LLMs to eliminate hallucinations and save battery:
  * **Emergency & Safety Guards:** Immediately interrupts ongoing TTS speech during hazards and blocks unsafe advice (e.g., confirming whether it is safe to cross a street).
  * **Scene-Grounded Templates:** Constructs natural Arabic sentences from vision metrics (converting distances to spoken Arabic like `"متر ونصف"` and mapping directions) for scene description, colors, distances, and object search.
  * **Short-Term Context Memory:** Remembers the last referenced object to resolve pronouns in follow-up questions (e.g., `"شو لونه؟"`, `"كم يبعد؟"`).
  * **Continuous Hazard Monitor (`monitor`):** Periodically evaluates vision frames to trigger automatic collision/vehicle alerts with a cooldown mechanism to avoid repetitive warnings.
* **Stage B: Small LLM Fallback (`Small LLM`)**
  * Invoked only for general conversational queries not handled by rules, constrained by a strict system prompt to prevent fabricating objects outside the current scene.
  * **Sentence-by-Sentence Streaming:** Streams output sentence by sentence (`on_sentence`) so the TTS engine starts speaking immediately.
  * **Pluggable Backends:** Supports local execution via `llama.cpp` (GGUF models like `Qwen3-1.7B`), `Ollama`, or `HuggingFace Transformers`, with automatic memory unloading after idle periods (`idle unload`).

---

## Setup & Usage

### Installation

```bash
pip install numpy scipy sounddevice faster-whisper silero-vad torch sentence-transformers scikit-learn joblib
```

### Running the STT & NLU Pipeline (`stt-model.py`)

```bash
# Train and save the intent classification SVM model
python stt-model.py --train

# Test NLU intent classification via text without a microphone
python stt-model.py --text "شو قدامي"

# Run the live real-time microphone pipeline
python stt-model.py
```

### Running the Hybrid Responder (`hybrid_responder.py`)

```bash
# Run built-in rule-based scenarios without an LLM
python hybrid_responder.py --demo

# Test interactive chat with Qwen3 via Ollama
python hybrid_responder.py --chat --llm ollama:qwen3:1.7b --no-think
```
