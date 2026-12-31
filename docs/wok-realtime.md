# wok-realtime (future project, post-wok)

Goal: a real-time multimodal model that takes **16 kHz audio** and **11–15 FPS video** streams, talks back naturally (with barge-in / interruptions), and can drive the computer (general computer use + drawing) — like OpenAI's Skydive, but small, local, and fast.

## Reference: OpenAI Skydive (Dec 2026)
- Real-time computer-use feature in the ChatGPT desktop app (macOS).
- Streams a **live video feed of the whole desktop** + voice input to the model; clicks, types, navigates in real time.
- **10–26× faster** than prior ChatGPT computer use; OSWorld 2.1 tasks in ~2 min (vs ~11 min), similar accuracy.
- Accepts voice or text instructions; real-time feedback and steering; user can take over mouse at any time.
- Draws **overlays** on screen to show what it's doing; pauses for review before sensitive actions (send message, delete files).
- Powered by the GPT-6 model family; safety architecture with transcripts/summaries on flagged concerns.

## What "Vector" is
The new layer that makes this work: a **real-time fusion/overlay layer** on top of wok that:
- Ingests interleaved audio (16 kHz) + video (11–15 FPS) tokens as a live stream.
- Maintains streaming temporal state (no per-frame screenshot round-trips — the old loop was screenshot → model → screenshot).
- Emits actions (click, type, navigate, draw) plus spoken replies with barge-in/interruption support.
- Renders on-screen overlays to narrate what it's doing.

## Architecture sketch
- **Backbone:** wok (100M decoder-only LLM, kept small for speed).
- **Vector layer (new):** cross-modal fusion layer connecting audio/video encoders to the backbone; streaming temporal state + action decoder.
- **Audio encoder:** 16 kHz → mel-spectrogram → small conv/transformer encoder (Whisper-style, downsampled to ~50 Hz tokens).
- **Video encoder:** low-res frames (e.g. 224×224) → small ViT/ConvNet → per-frame tokens, temporal pooling to match audio cadence.
- **Output:** text tokens + tool calls (already in wok) + TTS tokens for spoken replies + action JSON (click/type/scroll/draw).

## Capabilities
- Live talking with natural interruptions (VAD + barge-in detection + incremental decode).
- General computer use: screen understanding via live video + tool calling (mouse/keyboard JSON actions).
- Drawing: canvas/drawing tool calls driven by voice + vision, with on-screen overlays.
- Safety: pause before sensitive actions; user can take over mouse at any time.

## Sequencing
1. Finish wok: pretrain 500M–1B tokens → SFT (chat + code + tools) → DPO → stabilize + eval.
2. Design and unit-test the Vector fusion layer in isolation (audio/video token alignment, streaming state, action decoding).
3. Build wok-realtime on top, reusing wok's tokenizer, tool protocol, and int8 CPU inference path.

## Notes
- Keep the realtime model small enough for CPU/GPU-lite deployment; reuse wok's 100M backbone and int8 inference.
- Audio/video encoders can be trained jointly or distilled from public models; wok weights stay "from scratch."
- Interruption handling needs streaming decode + a VAD sidecar, not just the LLM.
- The key speed trick from Skydive: stream audio+video continuously instead of screenshot→model→screenshot loops.