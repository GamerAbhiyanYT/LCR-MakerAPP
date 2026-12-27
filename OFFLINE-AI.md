# Offline AI transcription

LRC Maker uses whisper.cpp locally. The multilingual ggml-base model is downloaded once to app-private storage; audio is decoded on-device and passed to the native Whisper engine. No audio or transcript is sent to an API.

## Modes
- Song lyrics: Whisper transcription on music. Singing recognition is best-effort and can be inaccurate with loud instruments, backing vocals, or effects.
- Speech: ordinary speech transcription.

## Model
The first implementation uses the multilingual ggml-base model (~148 MB). Internet is needed only for the first model download. Once downloaded, transcription works offline.

## Build
The Android NDK/CMake build fetches whisper.cpp v1.7.6 from its upstream repository during CI. The model itself is not bundled in the APK.
