<!--fx-->
<div align="center">
<img src="https://capsule-render.vercel.app/api?type=waving&section=header&height=300&color=0:0d0221,40:7a1fa2,70:b5179e,100:ff2bd6&text=LAX%20V2&fontColor=ffe6fa&fontSize=88&fontAlignY=36&desc=Local%20AI%20eXperience&descSize=26&descAlignY=58&animation=twinkling" width="100%" alt="LAX V2 - Local AI eXperience">
<br>
<img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=700&size=24&duration=3200&pause=900&color=FF2BD6&center=true&vCenter=true&repeat=true&width=780&height=50&lines=Personal+AI+Companion;Hybrid+Voice+AI+Desktop+Agent;Local+Voice.+Cloud+Intelligence." alt="Personal AI Companion. Hybrid Voice AI Desktop Agent. Local Voice. Cloud Intelligence.">
<br>
<img src="https://img.shields.io/badge/Python-3.11-ff2bd6?style=for-the-badge&labelColor=0d0221&logo=python&logoColor=ff8be6" alt="Python 3.11">
<img src="https://img.shields.io/badge/GUI-Tkinter-ff2bd6?style=for-the-badge&labelColor=0d0221" alt="GUI Tkinter">
<img src="https://img.shields.io/badge/Platform-Windows%2010%20/%2011-ff2bd6?style=for-the-badge&labelColor=0d0221" alt="Platform Windows 10 / 11">
<img src="https://img.shields.io/badge/Tests-85%20passed-ff2bd6?style=for-the-badge&labelColor=0d0221" alt="Tests 85 passed">
<img src="https://img.shields.io/badge/License-MIT-ff2bd6?style=for-the-badge&labelColor=0d0221" alt="License MIT">
</div>
<!--/fx-->
 
# LAX V2 - Local AI eXperience
 
**Personal AI Companion | Hybrid Voice AI Desktop Agent**
 
*Local Voice. Cloud Intelligence.*
 
LAX is a Windows desktop AI companion built to run on the laptop I have, not on an assumed high-end workstation. It combines a Python/Tkinter desktop application, on-device speech recognition and speech output, a configurable cloud or local LLM, persistent memory, and confirmation-gated desktop automation.
 
I am **Karthikeyan S**, a college student studying Artificial Intelligence and Data Science. I started LAX to improve my knowledge by building and testing a complete AI application: audio input, inference, memory, user interface, automation, privacy boundaries, and evaluation. LAX V2 continues the work in [LAX V1](https://github.com/karthikeyan-crypto/LAX_AI_V1).
 
> **Version note:** This is the V2 project iteration in the LAX V1 -> V2 project history. The Python package, web package, and model manifest currently use version `4.0.0`; that internal version value is separate from the V1/V2 repository names.
 
<!--fx-->
<div align="center">
<img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=700&size=15&duration=2600&pause=700&color=FF2BD6&center=true&vCenter=true&repeat=true&width=600&height=26&lines=%E2%9C%A6+%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0+%E2%9C%A6" alt="">
<br>
<img src="https://capsule-render.vercel.app/api?type=rect&height=4&color=0:0d0221,50:ff2bd6,100:0d0221" width="100%" alt="">
</div>
<!--/fx-->
 
## Contents
 
1. [Project at a glance](#1-project-at-a-glance)
2. [Target laptop and design decisions](#2-target-laptop-and-design-decisions)
3. [Choose a language-model mode](#3-choose-a-language-model-mode)
4. [Architecture and data flow](#4-architecture-and-data-flow)
5. [Features](#5-features)
6. [Models and model files](#6-models-and-model-files)
7. [Install and run the desktop application](#7-install-and-run-the-desktop-application)
8. [Use the cloud LLM](#8-use-the-cloud-llm)
9. [Run without a cloud LLM](#9-run-without-a-cloud-llm)
10. [Use cloud-first hybrid fallback](#10-use-cloud-first-hybrid-fallback)
11. [Personalization and configuration](#11-personalization-and-configuration)
12. [Voice, memory, automation, and WhatsApp workflows](#12-voice-memory-automation-and-whatsapp-workflows)
13. [Desktop GUI and web dashboard](#13-desktop-gui-and-web-dashboard)
14. [Privacy and security](#14-privacy-and-security)
15. [Tests, benchmarks, and development](#15-tests-benchmarks-and-development)
16. [Known limitations and release readiness](#16-known-limitations-and-release-readiness)
17. [What changed from V1 to V2](#17-what-changed-from-v1-to-v2)
18. [What I studied and practiced](#18-what-i-studied-and-practiced)
19. [Repository guide](#19-repository-guide)
20. [License](#20-license)
21. [Implementation and reconstruction specification](#21-implementation-and-reconstruction-specification)
 
<!--fx-->
<div align="center">
<img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=700&size=15&duration=2600&pause=700&color=FF2BD6&center=true&vCenter=true&repeat=true&width=600&height=26&lines=%E2%9C%A6+%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0+%E2%9C%A6" alt="">
<br>
<img src="https://capsule-render.vercel.app/api?type=rect&height=4&color=0:0d0221,50:ff2bd6,100:0d0221" width="100%" alt="">
</div>
<!--/fx-->
 
## 1. Project at a glance
 
| Area | LAX V2 |
|---|---|
| Desktop application | Python 3.11, Tkinter, multiprocessing |
| Main target | HP 15s-du5023TU, Intel Core i3-6006U, 4 GB RAM, Intel HD Graphics 520 |
| CPU compatibility | 2 physical cores / 4 logical processors; AVX2 is not available on the checked laptop |
| Default LLM mode | Cloud-only; the laptop does not start a local LLM by default |
| Cloud LLM target | Qwen2.5-3B-Instruct Q4_K_M on a separately administered 4-vCPU / 8-GB Linux server |
| Local speech | Silero VAD, Whisper Base English INT8, and Piper Amy Medium run on the laptop |
| Optional local LLM | Qwen2.5-0.5B-Instruct Q4_K_M using a compatible non-AVX2 `llama-server` build |
| Memory | SQLite, FTS5 full-text search, and optional local MiniLM embeddings |
| Automation | Allowlisted tools, workspace path checks, confirmation gates, and a dedicated local Edge profile |
| Web component | Optional React/Vite source and model-manifest inspector; it is separate from the Tkinter application |
| Project license | MIT; each downloaded model has its own license and source in `lax/model_manifest.json` |
 
The desktop app is a hybrid system, not a claim that every component runs locally in the default configuration. Local speech processing converts microphone audio into text. In cloud mode, LAX sends the text request and the prompt/context needed for the answer to the configured LAX cloud gateway. Audio capture, speech recognition, speech synthesis, the GUI, and local memory remain on the laptop.
 
<!--fx-->
<div align="center">
<img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=700&size=15&duration=2600&pause=700&color=FF2BD6&center=true&vCenter=true&repeat=true&width=600&height=26&lines=%E2%9C%A6+%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0+%E2%9C%A6" alt="">
<br>
<img src="https://capsule-render.vercel.app/api?type=rect&height=4&color=0:0d0221,50:ff2bd6,100:0d0221" width="100%" alt="">
</div>
<!--/fx-->
 
## 2. Target laptop and design decisions
 
The target machine has limited memory and no AVX2-capable CPU. That directly affects which models and binaries are appropriate:
 
* **Keep the default cloud LLM setting.** A 3B model is hosted away from the laptop; the 4-GB laptop runs the GUI and speech pipeline instead.
* **Do not use an AVX2-only llama.cpp binary locally.** The optional local LLM needs a Windows x64 build compatible with the laptop's instruction set, such as the `win-noavx-x64` build.
* **Keep CPU inference and thread counts bounded.** The default speech engines use two inference threads where configured. The integrated GPU is not treated as a CUDA inference device.
* **Treat RAM as a live constraint.** The GUI reports system RAM used and available, and LAX checks both the process tree and available system memory. The amount available changes with Windows, the browser, and other running applications.
* **Keep the microphone opt-in.** Listening is stopped on launch by default; the user starts it from the GUI.
 
These are resource-aware design choices, not a guarantee that every combination of optional models and desktop applications will fit comfortably in 4 GB. A local LLM adds memory use on top of Windows, the GUI, local ASR/TTS, and any browser session.
 
### Hardware check
 
Run this from the project virtual environment before benchmarking or enabling an optional local model:
 
```powershell
python -m lax.scripts.benchmark --check-only
```
 
The command reports CPU instruction-set support, core counts, total RAM, and currently available RAM without starting `llama-server`. Install the project dependencies first so `psutil` is available; the script's fallback behavior in a bare Python installation cannot reliably distinguish physical from logical core counts.
 
<!--fx-->
<div align="center">
<img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=700&size=15&duration=2600&pause=700&color=FF2BD6&center=true&vCenter=true&repeat=true&width=600&height=26&lines=%E2%9C%A6+%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0+%E2%9C%A6" alt="">
<br>
<img src="https://capsule-render.vercel.app/api?type=rect&height=4&color=0:0d0221,50:ff2bd6,100:0d0221" width="100%" alt="">
</div>
<!--/fx-->
 
## 3. Choose a language-model mode
 
The LLM mode is controlled in `lax/config.toml`, with private overrides in `lax/config.local.toml`.
 
| Mode | Configuration | Behavior | Best fit |
|---|---|---|---|
| **Cloud** (default) | `provider_mode = "cloud"` and `enable_local_fallback = false` | Uses the configured cloud gateway. If it is unavailable, LAX does not silently start a local LLM. | Recommended for this 4-GB laptop |
| **Local** | `provider_mode = "local"` | Uses the local `llama-server` and local GGUF model. Cloud credentials are not required. | Users who do not want cloud LLM inference and accept slower, smaller-model responses |
| **Hybrid** | `provider_mode = "hybrid"` and `enable_local_fallback = true` | Uses cloud first and can start the local model when cloud is unavailable. It can stop the local server again after cloud recovery. | Users who need an offline fallback and have installed the local binary/model |
 
The local fallback is not a cloud replacement hidden inside the default. It is opt-in and requires a separately downloaded model and a CPU-compatible `llama-server` binary. The repository's default speech-model setup does not install either of those local LLM files.
 
<!--fx-->
<p align="center"><b>◢◤ LLM MODE SELECTION ◥◣</b><br><sub>Cloud, Local and Hybrid modes at a glance</sub></p>
 
```mermaid
%%{init: {"theme":"base","themeVariables":{"primaryColor":"#2a0536","primaryTextColor":"#ffe6fa","primaryBorderColor":"#ff2bd6","lineColor":"#ff2bd6","secondaryColor":"#3a0ca3","tertiaryColor":"#0d0221","clusterBkg":"#14031f","clusterBorder":"#ff2bd6","edgeLabelBackground":"#0d0221","textColor":"#ffe6fa","titleColor":"#ff8be6","fontFamily":"Fira Code, Consolas, monospace","actorBkg":"#2a0536","actorBorder":"#ff2bd6","actorTextColor":"#ffe6fa","actorLineColor":"#b5179e","signalColor":"#ff2bd6","signalTextColor":"#ffe6fa","noteBkgColor":"#0d0221","noteTextColor":"#2de2e6","noteBorderColor":"#2de2e6","labelBoxBkgColor":"#2a0536","labelBoxBorderColor":"#ff2bd6","labelTextColor":"#ffe6fa","loopTextColor":"#ffe6fa","activationBkgColor":"#7a1fa2","activationBorderColor":"#ff2bd6","sequenceNumberColor":"#0d0221","stateBkg":"#2a0536","stateLabelColor":"#ffe6fa","transitionColor":"#ff2bd6","transitionLabelColor":"#ff8be6","specialStateColor":"#2de2e6"}}}%%
flowchart LR
  CFG["⚙️ lax/config.toml<br/>+ lax/config.local.toml"]:::neon --> MODE{"provider_mode"}:::hot
  MODE -->|"cloud (default)"| C1["☁️ Cloud gateway<br/>enable_local_fallback = false"]:::cloud
  MODE -->|"local"| L1["🖥️ Local llama-server<br/>+ local GGUF model"]:::neon
  MODE -->|"hybrid"| H1["☁️ Cloud first"]:::cloud
  C1 -->|"gateway unavailable"| X1["⛔ Reported — no silent<br/>local LLM start"]:::stop
  H1 -->|"cloud unavailable"| L2["🖥️ Local fallback starts"]:::neon
  L2 -.->|"cloud recovers"| H1
  classDef neon fill:#2a0536,stroke:#ff2bd6,stroke-width:2px,color:#ffe6fa;
classDef cloud fill:#0b1d3a,stroke:#2de2e6,stroke-width:2px,color:#d6fbff;
classDef hot fill:#7a1fa2,stroke:#ff8be6,stroke-width:3px,color:#ffffff;
classDef stop fill:#3b0a1e,stroke:#ff4d6d,stroke-width:2px,color:#ffd6de;
```
<!--/fx-->
 
<!--fx-->
<div align="center">
<img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=700&size=15&duration=2600&pause=700&color=FF2BD6&center=true&vCenter=true&repeat=true&width=600&height=26&lines=%E2%9C%A6+%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0+%E2%9C%A6" alt="">
<br>
<img src="https://capsule-render.vercel.app/api?type=rect&height=4&color=0:0d0221,50:ff2bd6,100:0d0221" width="100%" alt="">
</div>
<!--/fx-->
 
## 4. Architecture and data flow
 
LAX runs four cooperating processes: the Tkinter GUI plus three workers. They exchange typed events through bounded multiprocessing queues in `lax/core/ipc.py`.
 
```text
                         CLOUD MODE (optional remote host)
                    +----------------------------------------+
                    | LAX authenticated HTTP gateway         |
                    | llama-server + Qwen2.5-3B / Granite    |
                    +-------------------^--------------------+
                                        | HTTPS + Bearer token
                                        | text, prompt and context
                                        |
+---------------------- WINDOWS LAPTOP ----------------------------------+
|                                                                         |
|  Microphone --> LAX-Audio --> LAX-Speech --> LAX-Brain <--> SQLite      |
|                  | VAD       | Whisper      | context,       memory     |
|                  | echo      | local TTS    | persona,         |       |
|                  | guard     |              | LLM, tools       |       |
|                  +------------ IPC queues -------------------+         |
|                                                               |         |
|                                                     Tkinter GUI         |
|                                                     + local tools       |
|                                                     + local Edge        |
+--------------------------------------------------------------------------+
```
 
<!--fx-->
<p align="center"><b>◢◤ SYSTEM ARCHITECTURE ◥◣</b><br><sub>Mirrors the ASCII diagram above — audio, speech, brain and GUI exchange typed events through IPC queues</sub></p>
 
```mermaid
%%{init: {"theme":"base","themeVariables":{"primaryColor":"#2a0536","primaryTextColor":"#ffe6fa","primaryBorderColor":"#ff2bd6","lineColor":"#ff2bd6","secondaryColor":"#3a0ca3","tertiaryColor":"#0d0221","clusterBkg":"#14031f","clusterBorder":"#ff2bd6","edgeLabelBackground":"#0d0221","textColor":"#ffe6fa","titleColor":"#ff8be6","fontFamily":"Fira Code, Consolas, monospace","actorBkg":"#2a0536","actorBorder":"#ff2bd6","actorTextColor":"#ffe6fa","actorLineColor":"#b5179e","signalColor":"#ff2bd6","signalTextColor":"#ffe6fa","noteBkgColor":"#0d0221","noteTextColor":"#2de2e6","noteBorderColor":"#2de2e6","labelBoxBkgColor":"#2a0536","labelBoxBorderColor":"#ff2bd6","labelTextColor":"#ffe6fa","loopTextColor":"#ffe6fa","activationBkgColor":"#7a1fa2","activationBorderColor":"#ff2bd6","sequenceNumberColor":"#0d0221","stateBkg":"#2a0536","stateLabelColor":"#ffe6fa","transitionColor":"#ff2bd6","transitionLabelColor":"#ff8be6","specialStateColor":"#2de2e6"}}}%%
flowchart TB
  subgraph CLOUD["☁️ CLOUD MODE — optional remote host"]
    GW["LAX authenticated HTTP gateway<br/>llama-server + Qwen2.5-3B / Granite"]:::cloud
  end
  subgraph LAPTOP["💻 WINDOWS LAPTOP — four cooperating processes over bounded IPC queues"]
    MIC(["🎙️ Microphone"]):::neon --> AUD["LAX-Audio<br/>VAD · echo guard · playback"]:::neon
    AUD --> SPE["LAX-Speech<br/>Whisper ASR · local TTS"]:::neon
    SPE --> BRA["🧠 LAX-Brain<br/>context · persona · LLM · tools"]:::hot
    BRA <--> DB[("🗄️ SQLite<br/>memory")]:::neon
    BRA --> GUI["🖥️ Tkinter GUI<br/>+ local tools + local Edge"]:::neon
  end
  BRA <==>|"HTTPS + Bearer token<br/>text, prompt and context"| GW
  classDef neon fill:#2a0536,stroke:#ff2bd6,stroke-width:2px,color:#ffe6fa;
classDef cloud fill:#0b1d3a,stroke:#2de2e6,stroke-width:2px,color:#d6fbff;
classDef hot fill:#7a1fa2,stroke:#ff8be6,stroke-width:3px,color:#ffffff;
classDef stop fill:#3b0a1e,stroke:#ff4d6d,stroke-width:2px,color:#ffd6de;
```
<!--/fx-->
 
| Process | Main code | Responsibility |
|---|---|---|
| GUI | `lax/gui/app.py`, `lax/gui/avatar.py` | Chat window, text input, listening controls, captions, VAD meter, cloud status, RAM status, avatar, and memory editor |
| Audio | `lax/audio/capture.py`, `vad.py`, `continuous.py`, `playback.py`, `barge_in.py` | Microphone capture, sample-rate/channel normalization, VAD, echo guard, playback, and optional headphone barge-in |
| Speech | `lax/audio/asr.py`, `lax/audio/tts.py` | Offline speech recognition and local speech synthesis |
| Brain | `lax/main.py`, `lax/brain/`, `lax/memory/`, `lax/automation/` | Conversation context, cloud/local LLM client, persona, emotion, memory, planning, and policy-checked tools |
 
### Conversation and privacy boundary
 
1. The audio worker captures microphone data only after the user starts listening.
2. VAD identifies speech; the speech worker transcribes it locally. Typed messages are also accepted by the GUI.
3. In cloud mode, LAX sends the text request and the prompt/context required for the response to the configured cloud gateway over the configured endpoint. The cloud gateway does not need raw microphone audio for the LLM request.
4. LAX synthesizes spoken answers locally with the configured TTS engine and plays them through the local audio device.
5. In local mode, LLM inference also runs on the laptop. The app does not require cloud endpoint/key environment variables for that mode.
 
<!--fx-->
<p align="center"><b>◢◤ CONVERSATION FLOW ◥◣</b><br><sub>In local mode the LLM step also runs on the laptop; typed messages enter through the GUI</sub></p>
 
```mermaid
%%{init: {"theme":"base","themeVariables":{"primaryColor":"#2a0536","primaryTextColor":"#ffe6fa","primaryBorderColor":"#ff2bd6","lineColor":"#ff2bd6","secondaryColor":"#3a0ca3","tertiaryColor":"#0d0221","clusterBkg":"#14031f","clusterBorder":"#ff2bd6","edgeLabelBackground":"#0d0221","textColor":"#ffe6fa","titleColor":"#ff8be6","fontFamily":"Fira Code, Consolas, monospace","actorBkg":"#2a0536","actorBorder":"#ff2bd6","actorTextColor":"#ffe6fa","actorLineColor":"#b5179e","signalColor":"#ff2bd6","signalTextColor":"#ffe6fa","noteBkgColor":"#0d0221","noteTextColor":"#2de2e6","noteBorderColor":"#2de2e6","labelBoxBkgColor":"#2a0536","labelBoxBorderColor":"#ff2bd6","labelTextColor":"#ffe6fa","loopTextColor":"#ffe6fa","activationBkgColor":"#7a1fa2","activationBorderColor":"#ff2bd6","sequenceNumberColor":"#0d0221","stateBkg":"#2a0536","stateLabelColor":"#ffe6fa","transitionColor":"#ff2bd6","transitionLabelColor":"#ff8be6","specialStateColor":"#2de2e6"}}}%%
sequenceDiagram
  autonumber
  actor U as 🧑 User
  participant A as LAX-Audio
  participant S as LAX-Speech
  participant B as LAX-Brain
  participant C as ☁️ Cloud gateway
  U->>A: Start Listening (microphone is opt-in)
  A->>A: VAD detects speech
  A->>S: utterance audio
  S->>B: transcribed text (local ASR)
  Note over A,S: Raw microphone audio stays on the laptop
  B->>C: text request + prompt/context (HTTPS, Bearer)
  C-->>B: streamed response
  B->>S: sentences to synthesize
  S->>A: speech audio (local TTS)
  A-->>U: plays through the local audio device
```
<!--/fx-->
 
Using browser, search, WhatsApp, or other network tools can still contact those services when the user asks LAX to do so. “Local-only LLM” does not make external websites or messages offline.
 
<!--fx-->
<div align="center">
<img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=700&size=15&duration=2600&pause=700&color=FF2BD6&center=true&vCenter=true&repeat=true&width=600&height=26&lines=%E2%9C%A6+%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0+%E2%9C%A6" alt="">
<br>
<img src="https://capsule-render.vercel.app/api?type=rect&height=4&color=0:0d0221,50:ff2bd6,100:0d0221" width="100%" alt="">
</div>
<!--/fx-->
 
## 5. Features
 
### Voice interaction
 
* Continuous VAD-based listening without a wake phrase.
* The microphone is stopped by default. Use **Start Listening**, **Pause**, **Resume**, and **Stop Mic** in the desktop GUI.
* Default audio format is mono, 16 kHz, with 30-ms frames. The capture pipeline can normalize stereo input and resample devices.
* Silero VAD uses a pre-roll buffer to retain the start of a spoken phrase, a configurable silence boundary, and a maximum utterance duration.
* Default ASR is local Whisper Base English using CPU INT8. Optional selectable alternatives include Moonshine Tiny INT8 and Zipformer streaming models when their files are installed.
* Default TTS is local Piper Amy Medium at 22,050 Hz. The playback path handles mismatched sample rates; Supertonic v3 is an optional candidate.
* Half-duplex echo protection prevents the microphone from treating LAX's own speech as a new user request. Barge-in is opt-in and intended for headphone use.
* ASR failures, microphone disconnects, pause/resume, and consecutive turns have automated regression tests.
 
### LLM, planning, and conversation
 
* Cloud requests use the LAX gateway's OpenAI-compatible chat-completions endpoint and Bearer authentication.
* Cloud responses can stream to the local speech pipeline.
* Cloud or local LLM output can be used for structured, JSON-schema-constrained planning.
* Agent plans are bounded by `max_steps` (default `5`), use per-step timeouts, and pause for confirmation before configured risky actions.
* The LLM client tracks provider health and request IDs; cancellation is isolated to the active request.
* Two switchable persona profiles are available: `personal_companion` and `professional_assistant`.
* The emotion and persona layers are conversational features, not clinical assessments or claims of human emotion.
 
### Persistent memory
 
* SQLite stores conversation history and long-term memory under `data/`.
* FTS5 provides local full-text retrieval. An optional MiniLM INT8 ONNX encoder adds semantic similarity.
* Short-term context is bounded; the default keeps eight turns and injects at most four relevant long-term memories.
* Idle consolidation can extract multiple facts and update corrected memories.
* Memory edit paths update or clear stale embeddings. Tests cover credential-like content filtering.
* The GUI can list, add, edit, and delete memory records.
 
### Desktop and browser automation
 
The registry in `lax/automation/registry.py` exposes a bounded set of tools. Depending on platform and configuration, these include opening allowlisted apps and websites, checking system health, volume controls, bounded file search/read/write operations, and managed browser actions.
 
Safety boundaries include:
 
* No general-purpose arbitrary shell command exposed as a model tool.
* App targets and other supported actions are read from `lax/automation/allowlist.json`.
* Workspace file operations are confined to the configured workspace and reject path traversal and protected files.
* Risky operations pause for confirmation. Overwrites and other sensitive actions are not silently performed.
* Managed browser navigation validates hosts and redirect destinations to reduce SSRF risk.
* Browser-supplied content is treated as untrusted input rather than policy instructions.
 
### WhatsApp Web
 
* Uses locally installed Microsoft Edge through Playwright and a dedicated persistent profile at `data/browser_profile/edge_lax`.
* The first login is completed by scanning WhatsApp Web's QR code in the visible Edge window.
* Contact names are searched case-insensitively; ambiguous matches and mismatched name/phone details are handled before sending.
* Sending is draft-first: check the recipient and message, then explicitly confirm. A trusted GUI confirmation is available; sensitive voice confirmation follows the configured speaker policy.
* Documents are selected locally and uploaded through WhatsApp's **Document** attachment flow; files are checked against the configured size limit (32 MB by default) and bound to a confirmation flow.
* The app records a durable send journal to help avoid duplicate sends after uncertain outcomes.
* WhatsApp automation is not bulk messaging, does not provide calls, and is not a substitute for reviewing a recipient and draft yourself.
 
Example requests:
 
* “Open WhatsApp.”
* “Check WhatsApp status.”
* “Message [contact]” or “Message [contact] as [message].”
* After choosing among duplicate contacts, reply with the contact name; this only selects a recipient. LAX still requires a separate trusted send confirmation.
* After LAX asks what to send, “Send him [message]” drafts only the message text.
* “Search Google for Python Playwright documentation.”
 
The user must review and confirm a prepared outgoing message. Never test messaging with an unintended recipient.
 
<!--fx-->
<p align="center"><b>◢◤ WHATSAPP SEND FLOW ◥◣</b><br><sub>Draft-first: recipient and message are checked, then explicitly confirmed</sub></p>
 
```mermaid
%%{init: {"theme":"base","themeVariables":{"primaryColor":"#2a0536","primaryTextColor":"#ffe6fa","primaryBorderColor":"#ff2bd6","lineColor":"#ff2bd6","secondaryColor":"#3a0ca3","tertiaryColor":"#0d0221","clusterBkg":"#14031f","clusterBorder":"#ff2bd6","edgeLabelBackground":"#0d0221","textColor":"#ffe6fa","titleColor":"#ff8be6","fontFamily":"Fira Code, Consolas, monospace","actorBkg":"#2a0536","actorBorder":"#ff2bd6","actorTextColor":"#ffe6fa","actorLineColor":"#b5179e","signalColor":"#ff2bd6","signalTextColor":"#ffe6fa","noteBkgColor":"#0d0221","noteTextColor":"#2de2e6","noteBorderColor":"#2de2e6","labelBoxBkgColor":"#2a0536","labelBoxBorderColor":"#ff2bd6","labelTextColor":"#ffe6fa","loopTextColor":"#ffe6fa","activationBkgColor":"#7a1fa2","activationBorderColor":"#ff2bd6","sequenceNumberColor":"#0d0221","stateBkg":"#2a0536","stateLabelColor":"#ffe6fa","transitionColor":"#ff2bd6","transitionLabelColor":"#ff8be6","specialStateColor":"#2de2e6"}}}%%
flowchart LR
  R["💬 Request:<br/>Message [contact]"]:::neon --> F["🔎 Search contact<br/>(case-insensitive)"]:::neon
  F --> Q{"Ambiguous or mismatched<br/>name / phone?"}:::hot
  Q -->|"yes"| P["Resolve contact first<br/>(selects recipient only)"]:::neon --> D1
  Q -->|"no"| D1["📝 Draft message<br/>+ optional document"]:::neon
  D1 --> V["👀 User reviews<br/>recipient and draft"]:::neon
  V --> K{"Trusted send<br/>confirmation?"}:::hot
  K -->|"confirmed"| S["📤 Send via local Edge<br/>(Playwright)"]:::cloud --> J["📒 Durable send journal"]:::cloud
  K -->|"no"| N["⛔ Nothing is sent"]:::stop
  classDef neon fill:#2a0536,stroke:#ff2bd6,stroke-width:2px,color:#ffe6fa;
classDef cloud fill:#0b1d3a,stroke:#2de2e6,stroke-width:2px,color:#d6fbff;
classDef hot fill:#7a1fa2,stroke:#ff8be6,stroke-width:3px,color:#ffffff;
classDef stop fill:#3b0a1e,stroke:#ff4d6d,stroke-width:2px,color:#ffd6de;
```
<!--/fx-->
 
<!--fx-->
<div align="center">
<img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=700&size=15&duration=2600&pause=700&color=FF2BD6&center=true&vCenter=true&repeat=true&width=600&height=26&lines=%E2%9C%A6+%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0+%E2%9C%A6" alt="">
<br>
<img src="https://capsule-render.vercel.app/api?type=rect&height=4&color=0:0d0221,50:ff2bd6,100:0d0221" width="100%" alt="">
</div>
<!--/fx-->
 
## 6. Models and model files
 
`lax/model_manifest.json` is the source of truth for model IDs, licenses, URLs, expected files, roles, estimated storage, and estimated resident memory. The estimates are not measurements on every laptop.
 
**Model weights and runtime model assets are not included in this workspace or repository.** They were removed to reduce the project size. The model directories are retained as empty directories, with `.gitkeep` markers so GitHub preserves the intended layout. Do not commit downloaded weights, voice data, or model caches.
 
| Model | Role in this project | Status/default | Storage path | Approx. file / RSS estimate |
|---|---|---|---|---|
| Qwen2.5-3B-Instruct Q4_K_M | Primary cloud LLM | Cloud default; intended for the 4-vCPU / 8-GB server | `models/cloud/` on cloud host | 1,930 MB / 2,600 MB on server |
| Granite-3.3-2B-Instruct Q4_K_M | Secondary cloud candidate | Optional; not the default | `models/cloud/` on cloud host | 1,550 MB / 1,900 MB on server |
| Qwen2.5-0.5B-Instruct Q4_K_M | Local LLM fallback | Optional; disabled by default | `models/llama/` | 415 MB / 740 MB estimate |
| Silero VAD v4 | Local voice activity detection | Required local speech model | `models/sherpa/silero_vad.onnx` | 2 MB / 12 MB |
| Whisper Base English INT8 | Local offline ASR | Default local ASR | `models/asr/faster-whisper-base.en/` | 145 MB / 450 MB |
| Zipformer English 20M INT8 | Local streaming ASR | Optional alternative | `models/sherpa/streaming-zipformer-en-20M/` | 26 MB / 65 MB |
| Zipformer English 2023-06-26 INT8 | Local streaming ASR | Optional alternative | `models/sherpa/sherpa-onnx-streaming-zipformer-en-2023-06-26/` | 72 MB / 135 MB |
| Moonshine Tiny English INT8 | Local short-command ASR | Optional alternative | `models/sherpa/sherpa-onnx-moonshine-tiny-en-int8/` | 34 MB / 78 MB |
| Piper `en_US-amy-medium` | Local TTS | Default | `models/piper/` (including `espeak-ng-data/`) | 64 MB / 95 MB |
| Supertonic TTS v3 INT8 | Local TTS | Optional candidate | `models/tts/sherpa-onnx-supertonic-tts-int8/` | 78 MB / 120 MB |
| WeSpeaker CAM++ | Optional speaker verification | Off by default | `models/sherpa/wespeaker_en_voxceleb_CAM++.onnx` | 28 MB / 42 MB |
| MiniLM-L6-v2 INT8 | Optional semantic memory encoder | Optional; FTS5 still works without it | `models/memory/` | 23 MB / 45 MB |
 
Restore the default local speech models after installing Python dependencies:
 
```powershell
python -m lax.scripts.setup_models --check-only
python -m lax.scripts.setup_models
```
 
The first command reports the expected missing files before download. The second downloads Silero VAD, Whisper Base, and Piper from the HTTPS sources and pinned revision in `lax/model_manifest.json`. It does not download the local Qwen GGUF, a llama.cpp executable, or every optional ASR/TTS candidate. `--include-speaker` opts into WeSpeaker. The optional MiniLM entry also requires `vocab.txt`, but its current manifest provides only the ONNX URL; obtain both files from the upstream model source and verify `python -m lax.scripts.setup_models --include-memory --check-only` before enabling semantic memory.
 
The intended storage layout is:
 
```text
models/
|-- asr/faster-whisper-base.en/                  # Whisper snapshot files
|-- cloud/                                       # Cloud-hosted GGUF files (cloud host only)
|-- emotion/                                     # Optional emotion-classifier assets
|-- llama/                                       # Optional local GGUF and llama-server executable
|-- memory/                                      # Optional MiniLM ONNX and vocabulary
|-- piper/                                       # Piper ONNX, tokens, and eSpeak data
|   `-- espeak-ng-data/
|-- sherpa/                                      # Silero VAD, speaker model, sherpa model folders
|   |-- sherpa-onnx-moonshine-tiny-en-int8/
|   |-- sherpa-onnx-streaming-zipformer-en-2023-06-26/
|   `-- streaming-zipformer-en-20M/
`-- tts/sherpa-onnx-supertonic-tts-int8/         # Optional Supertonic assets
```
 
The script uses HTTPS, checks required paths, pins the Whisper snapshot to the manifest revision, and rejects unsafe archive extraction paths. Model code and weights have separate licenses; review the model's license in the manifest and at the upstream source before redistribution.
 
<!--fx-->
<div align="center">
<img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=700&size=15&duration=2600&pause=700&color=FF2BD6&center=true&vCenter=true&repeat=true&width=600&height=26&lines=%E2%9C%A6+%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0+%E2%9C%A6" alt="">
<br>
<img src="https://capsule-render.vercel.app/api?type=rect&height=4&color=0:0d0221,50:ff2bd6,100:0d0221" width="100%" alt="">
</div>
<!--/fx-->
 
## 7. Install and run the desktop application
 
### Requirements
 
* Windows 10 or 11, 64-bit.
* Python 3.11 (the CI matrix tests Python 3.11; project metadata allows Python `>=3.11,<3.13`).
* A working microphone and output device for voice use.
* Disk space and an internet connection for the initial Python package/model downloads.
* Microsoft Edge installed for the managed browser/WhatsApp features.
 
Open PowerShell in the root of the LAX V2 source tree:
 
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```
 
If PowerShell does not recognize `py`, install 64-bit Python 3.11 and use its `python.exe` to create the virtual environment. Keep using the activated `.venv` for setup, tests, and benchmarks so the pinned dependencies (including `psutil`) are available.
 
### Verify/download the default local speech models
 
```powershell
python -m lax.scripts.setup_models --check-only
python -m lax.scripts.setup_models
```
 
The first command is read-only. The second downloads any missing required local speech assets from the manifest. Optional models:
 
```powershell
python -m lax.scripts.setup_models --include-speaker
python -m lax.scripts.setup_models --include-memory
```
 
On a 4-GB machine, do not enable optional models without checking available RAM and measuring the combined workload.
 
### Run
 
For the default cloud mode, set the cloud variables as described in [Use the cloud LLM](#8-use-the-cloud-llm), then launch:
 
```powershell
python -m lax.main
```
 
The microphone starts stopped. Click **Start Listening** when ready. Use **Pause** or **Stop Mic** when you do not want LAX to listen. Use the chat input for typed messages.
 
<!--fx-->
<div align="center">
<img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=700&size=15&duration=2600&pause=700&color=FF2BD6&center=true&vCenter=true&repeat=true&width=600&height=26&lines=%E2%9C%A6+%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0+%E2%9C%A6" alt="">
<br>
<img src="https://capsule-render.vercel.app/api?type=rect&height=4&color=0:0d0221,50:ff2bd6,100:0d0221" width="100%" alt="">
</div>
<!--/fx-->
 
## 8. Use the cloud LLM
 
The cloud setup is a self-managed LAX gateway. It is separate from Monid and does not use a Monid API key.
 
### 8.1 Prepare the Linux cloud host
 
The documented target is a Linux host with 4 vCPUs and 8 GB RAM. The cloud setup script expects:
 
1. The LAX source tree (so `python3 -m lax.scripts.cloud_server_setup` can import the package).
2. A Linux `llama-server` executable compatible with that host. The setup script does not install/compile llama.cpp.
3. A TLS certificate and private key for direct HTTPS, or a reverse proxy that terminates HTTPS.
4. A long random Bearer token shared securely with the Windows client.
 
Generate a token on the server and keep it out of source control and logs:
 
```bash
export LAX_CLOUD_API_KEY="$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')"
```
 
Download and verify the recommended model, then start the TLS-protected gateway:
 
```bash
python3 -m lax.scripts.cloud_server_setup \
  --model qwen2.5-3b \
  --model-dir models/cloud \
  --llama-bin ./llama-server \
  --auto-download \
  --public-host 0.0.0.0 \
  --public-port 8443 \
  --internal-port 18080 \
  --threads 4 \
  --ctx-size 4096 \
  --tls-cert /path/to/fullchain.pem \
  --tls-key /path/to/privkey.pem
```
 
`--auto-download` downloads the GGUF if it is missing and validates the GGUF header. It does not fetch the `llama-server` binary. Check the script's options with:
 
```bash
python3 -m lax.scripts.cloud_server_setup --help
python3 -m lax.scripts.cloud_server_setup --list-models
```
 
The primary model is Qwen2.5-3B-Instruct Q4_K_M. `granite-3.3-2b` is an optional candidate. Use model IDs supported by the script or a verified local GGUF path; do not assume an arbitrary alias names a valid upstream model.
 
### 8.2 TLS and network exposure
 
Do not expose Bearer authentication over plain HTTP on a public interface.
 
* **Direct TLS:** provide both `--tls-cert` and `--tls-key`, as in the command above, and restrict inbound firewall access to the intended clients where possible.
* **Reverse-proxy TLS:** terminate HTTPS at a correctly configured Caddy/Nginx/other proxy and bind the LAX gateway to loopback. The script's `--allow-http-behind-proxy` option is only for a deployment where the proxy actually provides TLS:
 
```bash
python3 -m lax.scripts.cloud_server_setup \
  --model qwen2.5-3b \
  --llama-bin ./llama-server \
  --auto-download \
  --public-host 127.0.0.1 \
  --public-port 8443 \
  --internal-port 18080 \
  --threads 4 \
  --ctx-size 4096 \
  --allow-http-behind-proxy
```
 
Do not combine a public `0.0.0.0` bind and plain HTTP merely to bypass the TLS guard. The gateway uses Bearer authentication; the secret must be protected in transit.
 
### 8.3 Configure the Windows client
 
Set the **external HTTPS base URL** and the same gateway token in the PowerShell session that will start LAX:
 
```powershell
$env:LAX_CLOUD_ENDPOINT = "https://your-cloud-host.example:8443"
$env:LAX_CLOUD_API_KEY = "paste-the-LAX-gateway-token-here"
python -m lax.main
```
 
Use the gateway origin/base URL, such as `https://host:8443`; do not append `/v1`. LAX constructs its own `/health` and `/v1/chat/completions` paths.
 
These PowerShell environment values last for that terminal session. The application reads the names configured by `[cloud_llm].endpoint_env` and `[cloud_llm].api_key_env`. Do not put a real token in `config.toml`, `config.local.toml`, a README, a screenshot, or a committed `.env` file. Use a trusted secret storage method for persistent credentials; the project does not implement its own credential vault.
 
Check the GUI's cloud status after launch. When the gateway is unavailable in the default cloud-only mode, LAX reports that state and does not start a local LLM automatically.
 
<!--fx-->
<div align="center">
<img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=700&size=15&duration=2600&pause=700&color=FF2BD6&center=true&vCenter=true&repeat=true&width=600&height=26&lines=%E2%9C%A6+%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0+%E2%9C%A6" alt="">
<br>
<img src="https://capsule-render.vercel.app/api?type=rect&height=4&color=0:0d0221,50:ff2bd6,100:0d0221" width="100%" alt="">
</div>
<!--/fx-->
 
## 9. Run without a cloud LLM
 
The local-only LLM path is optional. It requires a compatible local binary and model that are **not present in the checked project environment** and are not installed by `setup_models.py`.
 
### 9.1 Install the optional local LLM files
 
1. Obtain a Windows x64 `llama-server.exe` build that supports the laptop CPU. The checked Core i3-6006U has no AVX2; do not use an AVX2-only build. Start at the [llama.cpp releases](https://github.com/ggml-org/llama.cpp/releases) and select a compatible non-AVX2 build.
2. Download the Qwen2.5-0.5B-Instruct Q4_K_M GGUF file listed in `lax/model_manifest.json`, from its [Hugging Face model source](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF).
3. Place the files at the default paths:
 
```text
models/llama/llama-server.exe
models/llama/qwen2.5-0.5b-instruct-q4_k_m.gguf
```
 
The manifest estimates about 415 MB on disk and about 740 MB resident memory for this local model. Actual RSS depends on context size, llama.cpp build, prompt, and other running applications. The 0.5B model is much smaller and less capable than the cloud 3B model.
 
### 9.2 Set local mode
 
Create `lax/config.local.toml` if it does not exist, or merge these values into the existing file:
 
```toml
[llm]
provider_mode = "local"
enable_local_fallback = true
server_binary = "models/llama/llama-server.exe"
model_path = "models/llama/qwen2.5-0.5b-instruct-q4_k_m.gguf"
host = "127.0.0.1"
port = 8080
ctx_size = 1536
threads = 2
batch_size = 128
 
[cloud_llm]
enabled = false
```
 
Then launch normally:
 
```powershell
python -m lax.main
```
 
The local server is restricted to loopback (`127.0.0.1`); LAX passes `--n-gpu-layers 0`, so inference is CPU-only. In `local` mode LAX uses the local server and does not need `LAX_CLOUD_ENDPOINT` or `LAX_CLOUD_API_KEY`. Unset those variables in the current PowerShell session if you want to avoid confusion:
 
```powershell
Remove-Item Env:LAX_CLOUD_ENDPOINT -ErrorAction SilentlyContinue
Remove-Item Env:LAX_CLOUD_API_KEY -ErrorAction SilentlyContinue
```
 
Do not use local mode until both files exist and the hardware check shows adequate free RAM. Close unnecessary applications, run `python -m lax.scripts.benchmark --check-only`, and test real latency and peak memory before relying on it.
 
### 9.3 Local speech without a local LLM
 
If the cloud is not configured and local mode is not enabled, LAX still has local GUI, voice capture, speech recognition/synthesis, memory, and deterministic approved actions, but it does not gain full LLM reasoning. This is different from a complete offline conversational LLM. To get LLM responses without a cloud, install the optional local model described above.
 
<!--fx-->
<div align="center">
<img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=700&size=15&duration=2600&pause=700&color=FF2BD6&center=true&vCenter=true&repeat=true&width=600&height=26&lines=%E2%9C%A6+%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0+%E2%9C%A6" alt="">
<br>
<img src="https://capsule-render.vercel.app/api?type=rect&height=4&color=0:0d0221,50:ff2bd6,100:0d0221" width="100%" alt="">
</div>
<!--/fx-->
 
## 10. Use cloud-first hybrid fallback
 
Hybrid mode uses the cloud when available and permits a local Qwen fallback when the cloud is unavailable. It needs both the cloud configuration and the local files from section 9.
 
Add or merge:
 
```toml
[llm]
provider_mode = "hybrid"
enable_local_fallback = true
start_local_on_boot = false
stop_local_when_cloud_recovers = true
server_binary = "models/llama/llama-server.exe"
model_path = "models/llama/qwen2.5-0.5b-instruct-q4_k_m.gguf"
```
 
Set the cloud environment variables as in section 8. The default `start_local_on_boot = false` avoids starting the local fallback at launch when a cloud endpoint is configured but unavailable; the fallback can start lazily when needed. If cloud recovers, LAX can stop the local server after active local requests finish. Hybrid mode can use more laptop RAM than cloud-only mode, so it is not the recommended default for this machine.
 
<!--fx-->
<div align="center">
<img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=700&size=15&duration=2600&pause=700&color=FF2BD6&center=true&vCenter=true&repeat=true&width=600&height=26&lines=%E2%9C%A6+%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0+%E2%9C%A6" alt="">
<br>
<img src="https://capsule-render.vercel.app/api?type=rect&height=4&color=0:0d0221,50:ff2bd6,100:0d0221" width="100%" alt="">
</div>
<!--/fx-->
 
## 11. Personalization and configuration
 
### Personalize Your LAX
 
`lax/config.toml` is the public baseline. At startup, `LaxConfig` merges `lax/config.local.toml` over it. The local override is ignored by Git. Copy the example once, then customize it:
 
```powershell
if (-not (Test-Path lax\config.local.toml)) {
    Copy-Item lax\config.example.toml lax\config.local.toml
}
```
 
Use neutral placeholders in the public configuration. Personal information, name hints, browser aliases, and tokens belong in the ignored local override or the relevant environment variable.
 
| TOML section | What it controls |
|---|---|
| `[app]` | Logging paths/rotation, RAM thresholds, polling intervals, and watchdogs |
| `[personalization]` | Owner name, preferred name/nickname, custom greeting, and terms of address |
| `[llm]` | Cloud/local/hybrid provider mode, local binary/model paths, loopback port, context, token and CPU limits |
| `[cloud_llm]` | Cloud enable flag, environment-variable names, model/context settings, timeouts, retries, and HTTPS enforcement |
| `[agent]` | Agent enablement, maximum plan steps, per-step timeout, retry count, and progress reporting |
| `[audio]` | Sample rate, input/output device selection, listening defaults, echo guard, barge-in, queue size, and resampling |
| `[vad]` | VAD model path, threshold, pre-roll, silence duration, and maximum utterance length |
| `[speaker]` | Optional speaker model, enrollment output, cosine threshold, and phrase limits |
| `[asr]` | Default ASR engine, model paths, CPU threads, beam size, chunk size, and local name/phrase hints |
| `[tts]` | TTS engine, model paths, thread count, output sample rate, and voice settings |
| `[persona]` | Persona profile, prompt directory, conversational style, and honesty settings |
| `[emotion]` | Optional speech/text emotion model paths and fusion weights |
| `[memory]` | SQLite path, optional embedding model, short-term turn count, retrieval count, and consolidation schedule |
| `[automation]` | Enable flag, allowlist, audit log, confirmation requirements, file search/read limits, and path root |
| `[browser]` | Browser executable, persistent profile directory, timeouts, visibility, and low-memory options |
| `[whatsapp]` | WhatsApp Web URL, contact aliases, confirmation/login timeouts, message length, and attachment limit |
| `[gui]` | Window title/size, frame rate, asset path, and avatar animation timing |
 
Example private personalization:
 
```toml
[personalization]
owner_name = "Your Name"
preferred_name = "Your Name"
preferred_nickname = "Your Nickname"
custom_greeting = "Welcome back, {owner_name}."
terms_of_address = ["friend"]
 
[asr]
name_hints = ["A name you say often"]
 
[audio]
auto_start_listening = false
continuous_listening_enabled = false
```
 
The ASR name hints are local recognition hints; they do not guarantee spelling accuracy. Review speech transcripts before confirming any consequential action.
 
<!--fx-->
<div align="center">
<img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=700&size=15&duration=2600&pause=700&color=FF2BD6&center=true&vCenter=true&repeat=true&width=600&height=26&lines=%E2%9C%A6+%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0+%E2%9C%A6" alt="">
<br>
<img src="https://capsule-render.vercel.app/api?type=rect&height=4&color=0:0d0221,50:ff2bd6,100:0d0221" width="100%" alt="">
</div>
<!--/fx-->
 
## 12. Voice, memory, automation, and WhatsApp workflows
 
### Starting and stopping voice input
 
1. Start LAX with `python -m lax.main`.
2. Verify the GUI shows the microphone as stopped/private.
3. Click **Start Listening** when you are ready to speak.
4. Use **Pause** to temporarily suspend capture, **Resume** to continue, and **Stop Mic** to end the listening session.
5. Use the text box when you prefer not to speak.
 
There is no wake-word requirement. Listening is explicit and independent from whether the cloud LLM is healthy.
 
### Persistent memory
 
Memory and logs are local files, normally under:
 
```text
data/memory/lax_memory.sqlite3
data/logs/
```
 
The database contains conversation/memory records and can contain personal information. Back it up only to a private location, and do not upload it as a debugging artifact without reviewing it. Use the GUI memory tab to inspect, correct, or delete saved items.
 
### Desktop actions
 
The action registry and `lax/automation/allowlist.json` define what LAX can attempt. To add an application or website, make an intentional allowlist/configuration change and test it; do not rely on model-generated executable paths. Risky actions can request explicit confirmation. The configured local trusted confirmation bar is not a general remote authorization mechanism.
 
### First-time WhatsApp login
 
1. Ensure Microsoft Edge is installed.
2. Start LAX and open WhatsApp through an available GUI/tool flow.
3. In the visible dedicated Edge window, open WhatsApp Web and scan the QR code from the WhatsApp mobile app's **Linked Devices** screen.
4. Edge retains this session in `data/browser_profile/edge_lax`; do not delete or share the profile if you want to remain signed in.
5. For a send request, check the matched contact, message draft, and any attachment. Confirm explicitly only after reviewing them.
 
WhatsApp selectors and website behavior can change. Treat a timeout or uncertain send as uncertain; do not assume that an automatic retry is safe.
 
<!--fx-->
<div align="center">
<img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=700&size=15&duration=2600&pause=700&color=FF2BD6&center=true&vCenter=true&repeat=true&width=600&height=26&lines=%E2%9C%A6+%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0+%E2%9C%A6" alt="">
<br>
<img src="https://capsule-render.vercel.app/api?type=rect&height=4&color=0:0d0221,50:ff2bd6,100:0d0221" width="100%" alt="">
</div>
<!--/fx-->
 
## 13. Desktop GUI and web dashboard
 
### Tkinter desktop app
 
The desktop GUI includes:
 
* Conversation history and text input.
* Listening controls, microphone state, live VAD level, and partial transcript display.
* Cloud/local provider status and persona selector.
* Avatar animation and mood/emotion status.
* SQLite memory inspector/editor.
* A RAM status label pinned at the bottom of the sidebar. It reports system RAM used/total and available RAM, with color indicating normal, low, or critical status. The brain worker refreshes health telemetry periodically; it is system RAM, not only the Python process RSS.
 
The visible web dashboard described below is not the Tkinter desktop application and does not control the microphone or show live system RAM.
 
### Optional React/Vite source and model inspector
 
The repository also contains a small React/Tailwind web page for inspecting an allowlisted set of LAX source files and model-manifest/disk status. It is a development/inspection surface, not the chat UI and not a cloud gateway.
 
From the repository root, with Node.js and npm installed:
 
```powershell
npm install
npm run dev
```
 
Open the local URL printed by the server (defaults to `http://127.0.0.1:3000`). The Express server defaults to loopback and has source-path confinement plus origin checks. Keep it on loopback; do not expose source-inspection endpoints on a public interface. `LAX_INSPECTOR_TOKEN` can protect API requests, but the current browser page does not provide a token-entry UI.
 
Available scripts:
 
```powershell
npm run lint
npm run build
```
 
`npm run lint` runs the TypeScript compiler with `--noEmit`. `npm run build` creates the Vite production assets. `npm run preview` is Vite's static preview and does not itself start the Express `/api/lax/*` endpoints; use the Express server for the full inspector. The Python CI workflow currently does not build or lint this web component.
 
<!--fx-->
<div align="center">
<img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=700&size=15&duration=2600&pause=700&color=FF2BD6&center=true&vCenter=true&repeat=true&width=600&height=26&lines=%E2%9C%A6+%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0+%E2%9C%A6" alt="">
<br>
<img src="https://capsule-render.vercel.app/api?type=rect&height=4&color=0:0d0221,50:ff2bd6,100:0d0221" width="100%" alt="">
</div>
<!--/fx-->
 
## 14. Privacy and security
 
### Data that stays on the laptop
 
* Raw microphone capture and local ASR processing.
* Local TTS synthesis and playback.
* SQLite memory, logs, voiceprint/enrollment data, and Edge's dedicated browser profile.
* Browser automation and WhatsApp Web interaction through the local Edge process.
 
### Data used by cloud mode
 
When cloud mode is active, the user's typed text or locally transcribed text, along with the relevant prompt/context for the requested response, is sent to the configured LAX cloud gateway. Do not include credentials, private messages, or other information in cloud prompts unless you have decided that the selected cloud host is appropriate for that data. Cloud hosting, network exposure, retention, and access are the operator's responsibility.
 
<!--fx-->
<p align="center"><b>◢◤ PRIVACY BOUNDARY ◥◣</b><br><sub>Cloud hosting, network exposure, retention and access are the operator's responsibility</sub></p>
 
```mermaid
%%{init: {"theme":"base","themeVariables":{"primaryColor":"#2a0536","primaryTextColor":"#ffe6fa","primaryBorderColor":"#ff2bd6","lineColor":"#ff2bd6","secondaryColor":"#3a0ca3","tertiaryColor":"#0d0221","clusterBkg":"#14031f","clusterBorder":"#ff2bd6","edgeLabelBackground":"#0d0221","textColor":"#ffe6fa","titleColor":"#ff8be6","fontFamily":"Fira Code, Consolas, monospace","actorBkg":"#2a0536","actorBorder":"#ff2bd6","actorTextColor":"#ffe6fa","actorLineColor":"#b5179e","signalColor":"#ff2bd6","signalTextColor":"#ffe6fa","noteBkgColor":"#0d0221","noteTextColor":"#2de2e6","noteBorderColor":"#2de2e6","labelBoxBkgColor":"#2a0536","labelBoxBorderColor":"#ff2bd6","labelTextColor":"#ffe6fa","loopTextColor":"#ffe6fa","activationBkgColor":"#7a1fa2","activationBorderColor":"#ff2bd6","sequenceNumberColor":"#0d0221","stateBkg":"#2a0536","stateLabelColor":"#ffe6fa","transitionColor":"#ff2bd6","transitionLabelColor":"#ff8be6","specialStateColor":"#2de2e6"}}}%%
flowchart LR
  subgraph LAP["💻 STAYS ON THE LAPTOP"]
    L1["🎙️ Raw microphone capture<br/>+ local ASR"]:::neon
    L2["🔊 Local TTS<br/>+ playback"]:::neon
    L3["🗄️ SQLite memory · logs<br/>voiceprint · Edge profile"]:::neon
    L4["🌐 Browser automation<br/>+ WhatsApp Web via local Edge"]:::neon
  end
  subgraph CLD["☁️ CLOUD MODE ONLY"]
    C1["Typed or transcribed text<br/>+ relevant prompt/context"]:::cloud
  end
  L1 -->|"text only"| C1
  classDef neon fill:#2a0536,stroke:#ff2bd6,stroke-width:2px,color:#ffe6fa;
classDef cloud fill:#0b1d3a,stroke:#2de2e6,stroke-width:2px,color:#d6fbff;
classDef hot fill:#7a1fa2,stroke:#ff8be6,stroke-width:3px,color:#ffffff;
classDef stop fill:#3b0a1e,stroke:#ff4d6d,stroke-width:2px,color:#ffd6de;
```
<!--/fx-->
 
### Security controls and limits
 
* Cloud endpoint authentication uses an LAX-specific Bearer token held in environment variables. It is not the Monid API key and should never be committed.
* Remote cloud endpoints require HTTPS by default. Plain HTTP is only appropriate for loopback or a carefully configured trusted TLS-terminating proxy.
* Local llama-server binds only to loopback.
* Risky automation uses allowlists and confirmation gates; WhatsApp sending uses a staged, confirmed flow and a local send journal.
* Optional voice matching can add a local check, but voice biometrics are not operating-system authentication and can produce false matches/rejections.
* Browser/LLM output is not inherently trustworthy. Review proposed actions and outgoing messages.
* Keep `data/`, `models/`, `lax/config.local.toml`, `.env` files, voiceprints, logs, and browser profiles private. The root `.gitignore` excludes these common runtime assets, but verify `git status` before publishing.
 
The project is an educational engineering project. These controls reduce risk; they are not a security certification or a guarantee against every failure or attack.
 
<!--fx-->
<div align="center">
<img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=700&size=15&duration=2600&pause=700&color=FF2BD6&center=true&vCenter=true&repeat=true&width=600&height=26&lines=%E2%9C%A6+%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0+%E2%9C%A6" alt="">
<br>
<img src="https://capsule-render.vercel.app/api?type=rect&height=4&color=0:0d0221,50:ff2bd6,100:0d0221" width="100%" alt="">
</div>
<!--/fx-->
 
## 15. Tests, benchmarks, and development
 
### Python test suite
 
Install the test/lint dependencies if needed:
 
```powershell
python -m pip install -r requirements-dev.txt
```
 
Run the complete Python suite:
 
```powershell
python -m unittest discover -s lax/tests -p "test_*.py" -v
```
 
The automated tests cover continuous voice state/edge cases, memory and agent behavior, cloud/local provider selection, confirmation and security regressions, model validation, and mocked browser/WhatsApp flows. In addition to these automated tests, the author has completed real-world testing of LAX V2 on the target Windows laptop, including its live voice, LLM, desktop automation, and WhatsApp workflows.
 
Run Ruff:
 
```powershell
ruff check lax/
```
 
### Hardware and performance checks
 
```powershell
python -m lax.scripts.benchmark --check-only
python -m lax.scripts.benchmark --profile-comparison
```
 
The first command checks hardware without starting an LLM. The profile-comparison report marks measurement provenance (for example, live measured, mocked, or estimate) and can cover LLM, ASR, TTS, and system metrics. Do not present an estimate as a live measurement. To export reports:
 
```powershell
python -m lax.scripts.benchmark `
  --profile-comparison `
  --output-json data/logs/benchmark_report.json `
  --output-csv data/logs/benchmark_report.csv
```
 
An LLM benchmark requires a compatible binary/model or an explicitly configured endpoint. Hardware check-only output without model rows is not an LLM quality or latency benchmark.
 
### CI
 
`.github/workflows/ci.yml` runs Python 3.11 jobs on Ubuntu and Windows. It compiles selected modules, validates TOML/JSON settings, runs Ruff, executes the unittest suite, and runs the benchmark report. The workflow does not run a Node/Vite build or physical microphone/WhatsApp tests; those real-world desktop workflows have been tested separately on the target Windows laptop.
 
### Optional training utilities
 
* `lax/scripts/train_emotion.py` trains the compact emotion classifier; its extra dependency is in `requirements-train.txt`.
* `lax/scripts/persona_finetune.py` contains an experimental LoRA/GGUF fine-tuning workflow. Its training stack is not part of `requirements.txt` or the small laptop target. Training a language model is not required to run LAX.
 
Training should be done only after reviewing the script, required hardware/dependencies, dataset provenance, model license, and the generated artifacts.
 
<!--fx-->
<div align="center">
<img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=700&size=15&duration=2600&pause=700&color=FF2BD6&center=true&vCenter=true&repeat=true&width=600&height=26&lines=%E2%9C%A6+%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0+%E2%9C%A6" alt="">
<br>
<img src="https://capsule-render.vercel.app/api?type=rect&height=4&color=0:0d0221,50:ff2bd6,100:0d0221" width="100%" alt="">
</div>
<!--/fx-->
 
## 16. Known limitations and release readiness
 
### Audit snapshot
 
The following validation notes combine the target Windows environment check (2026-12-26) with the latest repository test run and the author's subsequent real-world testing:
 
* Python 3.11.9 virtual environment.
* Hardware report: 2 physical / 4 logical CPU cores, AVX2 unavailable, 3.92 GiB usable RAM. Free RAM is a moving value; it was about 0.49 GiB at one check.
* `python -m lax.scripts.setup_models --check-only`: the three default local speech models (Silero VAD, Whisper Base, Piper) were present and valid.
* Latest GitHub Actions run: **85 automated tests passed on both Ubuntu and Windows**, alongside compilation, configuration validation, Ruff, and benchmark execution.
* The author has completed real-world testing of LAX V2 on the target Windows laptop, including live voice interaction, LLM use, desktop automation, and WhatsApp workflows.
* Optional local Qwen GGUF and `llama-server.exe` files are not bundled in the public repository; they must be installed separately when using local or hybrid LLM mode.
 
### Known limitations
 
* A 4-GB Windows laptop can run low on RAM, especially with browsers, Edge/WhatsApp, multiple apps, or optional models active.
* The local 0.5B model has weaker reasoning than the cloud 3B model and its binary/model are not bundled.
* Cloud quality/latency and availability depend on the remote host and network.
* ASR can misrecognize accents, names, noisy audio, and short utterances; review transcripts for consequential commands.
* Emotion labels and persona behavior are heuristic/model-assisted and can be wrong.
* Memory retrieval is relevance-based; not every spoken fact will be saved or retrieved.
* Browser interfaces can change, and external sites can fail or rate-limit automation.
* The React source inspector is a separate development utility and is not covered by the Python CI workflow. Its TypeScript and production-build checks are run separately with `npm run lint` and `npm run build`.
 
<!--fx-->
<div align="center">
<img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=700&size=15&duration=2600&pause=700&color=FF2BD6&center=true&vCenter=true&repeat=true&width=600&height=26&lines=%E2%9C%A6+%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0+%E2%9C%A6" alt="">
<br>
<img src="https://capsule-render.vercel.app/api?type=rect&height=4&color=0:0d0221,50:ff2bd6,100:0d0221" width="100%" alt="">
</div>
<!--/fx-->
 
## 17. What changed from V1 to V2
 
This comparison uses the public [LAX V1 repository and its documentation](https://github.com/karthikeyan-crypto/LAX_AI_V1) as the V1 baseline and the current V2 source/configuration as the V2 side. It describes the documented architecture and defaults, not a line-by-line Git diff.
 
| Topic | V1 documented approach | V2 approach |
|---|---|---|
| LLM placement | Offline-first local Qwen2.5-0.5B Q4_K_M through llama.cpp | Cloud-first Qwen2.5-3B on a separate gateway; local Qwen2.5-0.5B is opt-in |
| Network dependence | Local inference is the default | Cloud is the default, so full LLM answers need a healthy endpoint; no silent local fallback |
| Listening interaction | Wake phrase and wake-word model in the documented pipeline | Wake word removed; microphone starts only after the user presses Start Listening |
| Speaker verification | Enabled in V1's documented default configuration | Disabled for ordinary conversation; optional and used according to sensitive-action policy |
| Default ASR | Streaming Zipformer | Whisper Base English INT8; Zipformer and Moonshine are optional alternatives |
| CPU budget | Local LLM and voice models share the 4-GB laptop | The primary LLM is moved off the laptop; local CPU is reserved for speech/UI and approved actions |
| Provider resilience | Local model is the primary inference path | Explicit cloud-only, local-only, and opt-in hybrid modes, with request cancellation and health state |
| Planning | Rule-first and constrained structured fallback | Bounded multi-step planner (default maximum five steps), per-step timeouts, cancellation, and confirmation pause |
| Memory | SQLite/FTS5 with optional semantic components | Hybrid local retrieval, optional MiniLM embeddings, correction/update flows, and tested credential filtering |
| Browser/WhatsApp | V1 documents allowlisted Windows actions and browser basics | Managed local Edge profile, staged WhatsApp send/attachment confirmation, send journal, and expanded browser policy/tests |
| Configuration and models | Local model, wake-word, and speaker assets were central to setup | Manifest-driven local speech setup, explicit cloud gateway deployment, private local overrides, and optional local LLM assets |
| Evaluation and quality controls | Local benchmark and documented constraints | Expanded mocked integration/security tests, CI on Windows and Ubuntu, measurement provenance labels, and model manifest checks |
| Project surfaces | Tkinter desktop app | Tkinter desktop app plus optional React/Vite source/model inspector |
 
The largest architectural trade-off is deliberate: V1 prioritized offline-first LLM inference; V2 prioritizes stronger cloud reasoning while keeping speech and desktop operations local. Users who do not want cloud LLM inference can select local mode, but must install and validate the extra local LLM files.
 
<!--fx-->
<div align="center">
<img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=700&size=15&duration=2600&pause=700&color=FF2BD6&center=true&vCenter=true&repeat=true&width=600&height=26&lines=%E2%9C%A6+%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0+%E2%9C%A6" alt="">
<br>
<img src="https://capsule-render.vercel.app/api?type=rect&height=4&color=0:0d0221,50:ff2bd6,100:0d0221" width="100%" alt="">
</div>
<!--/fx-->
 
## 18. What I studied and practiced
 
LAX is also my learning project. These are the engineering topics I practiced while building it; they are not a claim that every model was trained from scratch.
 
### AI and machine-learning topics
 
* Quantized GGUF language models and CPU inference with llama.cpp.
* Cloud-hosted versus local inference, provider selection, streaming, latency, and fallback trade-offs.
* JSON-schema-constrained model output and bounded tool planning.
* Voice activity detection, speech recognition, speech synthesis, sample-rate conversion, and audio buffering.
* INT8 ONNX inference and the memory/latency trade-offs of model selection.
* Hybrid keyword and semantic retrieval using SQLite FTS5 and embeddings.
* Emotion classification and the limits of interpreting emotion from audio/text.
* Model artifact manifests, immutable revisions, file validation, and per-model licenses.
 
### Software engineering topics
 
* Python package structure, TOML configuration, local overrides, typing, logging, and process lifecycle.
* Multiprocessing, bounded queues, message protocols, state machines, cancellation, timeouts, and recovery.
* React, TypeScript, Vite, Tailwind CSS, Express routes, and a local source-inspection UI.
* SQLite schema design, full-text search, persistence, and data lifecycle.
* Allowlist design, path confinement, SSRF-aware URL validation, HMAC confirmation tickets, and audit logs.
* Browser automation with Playwright and visible-DOM validation for a changing website.
* Unit/integration testing, mocks, CI, WER/CER, hardware benchmarks, and distinguishing estimates from measurements.
* Resource-aware design: limiting CPU threads, keeping audio queues bounded, lazy model loading, and monitoring system RAM.
 
### Models I integrated or evaluated
 
* **Qwen2.5-3B-Instruct Q4_K_M:** intended cloud primary.
* **Granite-3.3-2B-Instruct Q4_K_M:** optional cloud candidate.
* **Qwen2.5-0.5B-Instruct Q4_K_M:** optional small local LLM/fallback.
* **Whisper Base English INT8:** default local ASR.
* **Zipformer and Moonshine Tiny:** optional local ASR alternatives.
* **Silero VAD v4:** local speech segmentation.
* **Piper Amy Medium and Supertonic v3:** local TTS baseline and optional candidate.
* **WeSpeaker CAM++:** optional local speaker verification.
* **MiniLM-L6-v2 INT8:** optional semantic memory encoder.
 
The model manifest is the authoritative place to check exact files, upstream links, revisions, licenses, and size estimates.
 
<!--fx-->
<div align="center">
<img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=700&size=15&duration=2600&pause=700&color=FF2BD6&center=true&vCenter=true&repeat=true&width=600&height=26&lines=%E2%9C%A6+%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0+%E2%9C%A6" alt="">
<br>
<img src="https://capsule-render.vercel.app/api?type=rect&height=4&color=0:0d0221,50:ff2bd6,100:0d0221" width="100%" alt="">
</div>
<!--/fx-->
 
## 19. Repository guide
 
```text
LAX_AI_V2/
|-- lax/
|   |-- audio/          # Capture, VAD, continuous voice, ASR, TTS, playback
|   |-- automation/     # Allowlist, tools, audit, browser policy, WhatsApp flows
|   |-- brain/          # LLM providers, context, persona, emotion, agent planning
|   |   `-- prompts/    # System prompt, examples, response templates
|   |-- core/           # Configuration, IPC, logging, state machine
|   |-- gui/            # Tkinter desktop app and avatar renderer
|   |-- memory/         # SQLite schema, retrieval, consolidation
|   |-- scripts/        # Model setup, cloud gateway, benchmarks, enrollment/training
|   |-- tests/          # Voice, agent, GUI, security, and browser/WhatsApp tests
|   |-- config.toml     # Public default configuration
|   |-- config.example.toml
|   |-- model_manifest.json
|   `-- main.py         # Desktop entry point
|-- src/                # React source/model inspector
|-- server.ts           # Local Express + Vite development/production server
|-- data/               # Runtime memory, logs, and browser profile (git-ignored)
|-- models/             # Empty model storage folders; only .gitkeep markers are tracked
|-- requirements*.txt   # Runtime, development, and optional training dependencies
|-- pyproject.toml      # Python package metadata and Ruff/pytest configuration
|-- package.json        # Web app scripts and dependencies
`-- .github/workflows/  # Python CI workflow
```
 
Runtime data is not source code. Do not commit `.venv/`, `node_modules/`, downloaded model files/caches, `data/`, personal configuration, local databases, voice recordings, or browser sessions. The `.gitkeep` files only preserve empty model destination folders.
 
<!--fx-->
<div align="center">
<img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=700&size=15&duration=2600&pause=700&color=FF2BD6&center=true&vCenter=true&repeat=true&width=600&height=26&lines=%E2%9C%A6+%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0+%E2%9C%A6" alt="">
<br>
<img src="https://capsule-render.vercel.app/api?type=rect&height=4&color=0:0d0221,50:ff2bd6,100:0d0221" width="100%" alt="">
</div>
<!--/fx-->
 
## 20. License
 
The LAX source code is licensed under the [MIT License](LICENSE). Downloaded model weights and third-party packages have their own terms; consult `lax/model_manifest.json` and each upstream project before use or redistribution.
 
<!--fx-->
<div align="center">
<img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=700&size=15&duration=2600&pause=700&color=FF2BD6&center=true&vCenter=true&repeat=true&width=600&height=26&lines=%E2%9C%A6+%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0%E2%96%B0+%E2%9C%A6" alt="">
<br>
<img src="https://capsule-render.vercel.app/api?type=rect&height=4&color=0:0d0221,50:ff2bd6,100:0d0221" width="100%" alt="">
</div>
<!--/fx-->
 
## 21. Implementation and reconstruction specification
 
### Can this README recreate the exact source code?
 
No. A prose document cannot reproduce the exact implementation, prompts, dependency behavior, or every tested edge case byte-for-byte. The source files and tests remain authoritative. This section records the system contracts and boundaries needed to create a compatible implementation from scratch; use it as an engineering specification, not as a substitute for the source distribution.
 
### Build order
 
1. Create the Python package and configuration loader (`lax/core/config.py`), then implement the finite state machine and typed multiprocessing message bus.
2. Implement local audio capture, VAD, ASR, TTS, and playback as independent services behind the IPC contract below. Keep model loading lazy and the microphone stopped by default.
3. Implement the Tkinter GUI and the four-process launcher. The GUI owns the window and user controls; the three child workers own audio, speech inference, and conversation/automation.
4. Implement local SQLite memory and retrieval, then the LLM provider client and conversation context.
5. Add the allowlisted automation registry, browser policy, WhatsApp staging/confirmation, and audit log. Treat every model and browser result as untrusted input.
6. Add model setup, cloud gateway deployment, evaluation scripts, and tests. Do not bundle downloaded model weights.
7. Build the optional React source inspector separately; it is not required to run the desktop application.
 
<!--fx-->
<p align="center"><b>◢◤ BUILD ORDER ◥◣</b><br><sub>Seven steps from configuration to the optional web inspector</sub></p>
 
```mermaid
%%{init: {"theme":"base","themeVariables":{"primaryColor":"#2a0536","primaryTextColor":"#ffe6fa","primaryBorderColor":"#ff2bd6","lineColor":"#ff2bd6","secondaryColor":"#3a0ca3","tertiaryColor":"#0d0221","clusterBkg":"#14031f","clusterBorder":"#ff2bd6","edgeLabelBackground":"#0d0221","textColor":"#ffe6fa","titleColor":"#ff8be6","fontFamily":"Fira Code, Consolas, monospace","actorBkg":"#2a0536","actorBorder":"#ff2bd6","actorTextColor":"#ffe6fa","actorLineColor":"#b5179e","signalColor":"#ff2bd6","signalTextColor":"#ffe6fa","noteBkgColor":"#0d0221","noteTextColor":"#2de2e6","noteBorderColor":"#2de2e6","labelBoxBkgColor":"#2a0536","labelBoxBorderColor":"#ff2bd6","labelTextColor":"#ffe6fa","loopTextColor":"#ffe6fa","activationBkgColor":"#7a1fa2","activationBorderColor":"#ff2bd6","sequenceNumberColor":"#0d0221","stateBkg":"#2a0536","stateLabelColor":"#ffe6fa","transitionColor":"#ff2bd6","transitionLabelColor":"#ff8be6","specialStateColor":"#2de2e6"}}}%%
flowchart LR
  S1["1 · Package + config<br/>state machine + IPC"]:::neon --> S2["2 · Audio services<br/>VAD · ASR · TTS · playback"]:::neon
  S2 --> S3["3 · Tkinter GUI<br/>+ four-process launcher"]:::neon
  S3 --> S4["4 · SQLite memory<br/>LLM client + context"]:::neon
  S4 --> S5["5 · Automation registry<br/>browser policy · WhatsApp"]:::hot
  S5 --> S6["6 · Model setup · gateway<br/>evaluation + tests"]:::neon
  S6 --> S7["7 · Optional React<br/>source inspector"]:::cloud
  classDef neon fill:#2a0536,stroke:#ff2bd6,stroke-width:2px,color:#ffe6fa;
classDef cloud fill:#0b1d3a,stroke:#2de2e6,stroke-width:2px,color:#d6fbff;
classDef hot fill:#7a1fa2,stroke:#ff8be6,stroke-width:3px,color:#ffffff;
classDef stop fill:#3b0a1e,stroke:#ff4d6d,stroke-width:2px,color:#ffd6de;
```
<!--/fx-->
 
### Rebuild environment and dependencies
 
The Python package requires 64-bit Python `>=3.11,<3.13`. The tested runtime is Python 3.11. The pinned runtime dependencies are `requests==2.32.3`, `psutil==6.1.1`, `sherpa-onnx==1.12.26`, `onnxruntime==1.20.1`, `faster-whisper==1.1.1`, `sounddevice==0.5.1`, `numpy==1.26.4`, `scipy==1.14.1`, `Pillow==11.1.0`, and `playwright==1.49.1`. Windows-only dependencies are `pycaw==20240210`, `comtypes==1.4.8`, and `PyAutoGUI==0.9.54`. The development set adds `ruff==0.9.6` and `pytest==8.3.4`; optional training adds `scikit-learn>=1.5.0`. `tomllib`, `sqlite3`, `tkinter`, `multiprocessing`, and other standard-library modules do not need separate packages.
 
The web inspector is a separate Node project described by `package.json`: React/React DOM 19, Vite 8, TypeScript 7, Tailwind CSS 4, Express 4, and the listed UI/runtime packages. `npm run lint` executes `tsc --noEmit`; `npm run build` runs Vite. Node packages are not required by the Python desktop app.
 
### Source module responsibilities
 
| Package/file | Required responsibility |
|---|---|
| `lax/main.py` | Create queues, start/stop worker processes, route events, own turn IDs, coordinate the Tkinter main loop, and clean up child processes on shutdown. |
| `lax/core/config.py` | Parse the base TOML, recursively merge the ignored local override, resolve relative paths against the project root, resolve personalization placeholders, and report memory health. |
| `lax/core/ipc.py` | Define event names, the `IpcMessage` envelope, bounded queues, nonblocking queue helpers, queue draining, and state broadcasts. |
| `lax/core/state_machine.py` | Enforce legal `IDLE`, `PAUSED`, `LISTENING`, `THINKING`, `SPEAKING`, and `INTERRUPTED` transitions and notify observers. |
| `lax/core/logging.py` | Configure process-specific rotating logs under `data/logs/`; keep personal/runtime logs out of source control. |
| `lax/audio/capture.py` | Capture microphone PCM only after explicit start; normalize channels/rate, monitor device failure, and support pause/resume/stop. |
| `lax/audio/vad.py`, `continuous.py` | Segment speech, retain pre-roll, enforce silence/utterance limits, and coordinate echo guard and listening state. |
| `lax/audio/asr.py` | Lazy-load the configured local recognizer, emit partial/final text, and recover from per-utterance inference errors. |
| `lax/audio/tts.py`, `playback.py` | Synthesize text locally, stream sentence audio, normalize sample rates, report playback state, and clear interrupted turns. |
| `lax/audio/barge_in.py`, `speaker.py` | Gate optional headphone barge-in and optional local speaker verification; neither is required for ordinary conversation. |
| `lax/brain/llm_client.py` | Implement cloud/local/hybrid provider state, authenticated HTTP/SSE, request-isolated cancellation, structured JSON output, health checks, and local server lifecycle. |
| `lax/brain/context.py`, `persona.py`, `emotion.py`, `agent.py` | Assemble bounded conversation context, choose persona, estimate conversational affect, plan bounded tool steps, and stream response sentences. |
| `lax/brain/prompts/` | Store the base system prompt, examples, and response templates separately from code. |
| `lax/memory/schema.sql`, `db.py` | Create and operate the SQLite memory/chat tables and FTS5 synchronization triggers described below. |
| `lax/memory/retrieval.py`, `consolidation.py` | Rank FTS5/optional embedding results, bound injected memories, consolidate idle chat, and apply forget/correction requests. |
| `lax/automation/allowlist.json`, `registry.py` | Define the allowed app/site/folder/tool surface, parse intents, validate proposals, stage risky actions, and require explicit confirmation. |
| `lax/automation/tools/` | Implement individual bounded OS/file/browser operations; enforce workspace confinement and host policy in the tool layer, not just prompts. |
| `lax/automation/browser_policy.py`, `browser_manager.py` | Validate navigation/redirects, redact sensitive data, and manage a dedicated visible local browser profile. |
| `lax/automation/whatsapp.py`, `whatsapp_state.py`, `tools/whatsapp_tools.py` | Search/disambiguate contacts, prepare drafts/attachments, bind confirmations to exact message details, journal sends, and prevent unsafe retries. |
| `lax/gui/app.py`, `avatar.py` | Provide Tkinter chat, listening and confirmation controls, status, memory editor, captions, and avatar rendering without blocking inference. |
| `lax/scripts/setup_models.py`, `model_manifest.json` | Validate and fetch only explicitly selected model assets into manifest paths using HTTPS and safe extraction. |
| `lax/scripts/cloud_server_setup.py` | Start an OpenAI-compatible local `llama-server` behind the authenticated LAX gateway; require TLS for remote access. |
| `lax/scripts/benchmark.py`, `evaluation/benchmark_dataset.json` | Separate live measurements from estimates/mocks and evaluate provider, voice, resource, and planning behavior. |
| `lax/tests/` | Exercise process/state transitions, model validation, memory persistence, provider selection, confirmation security, and mocked browser/WhatsApp behavior. |
| `src/`, `server.ts`, `vite.config.ts` | Optional local React inspector only. It serves an allowlisted source-file view and model manifest; it is not the desktop UI or LLM gateway. |
 
### IPC and state-machine contract
 
Every queue item has this shape:
 
```text
IpcMessage:
  event: EventType              # string-valued enum
  source: str                   # producing worker name
  payload: dict[str, Any]       # event-specific data
  timestamp: float              # Unix time when constructed
```
 
Audio payloads must be self-describing: `pcm_bytes`, integer `sample_rate`, integer `channels`, integer `turn_id`, and `audio_format` (default `float32_le`). Do not assume every device or TTS engine uses the same sample rate. Queues are bounded; when a queue is full, `safe_put` discards the oldest item before retrying, so payloads must not be the sole durable record of an action.
 
The event enum is the protocol vocabulary: `STATE_CHANGE`, `LISTENING_CONTROL`, `MIC_STATUS`, `SPEAKER_VERIFIED`, `SPEAKER_REJECTED`, `VAD_SPEECH_START`, `VAD_SPEECH_END`, `MIC_LEVEL`, `AUDIO_SPEECH_FRAME`, `AUDIO_UTTERANCE_READY`, `ASR_PARTIAL_TEXT`, `ASR_FINAL_TEXT`, `USER_TEXT_INPUT`, `LLM_TOKEN_CHUNK`, `LLM_SENTENCE_READY`, `LLM_RESPONSE_DONE`, `LLM_CANCEL`, `LLM_CONNECTION_STATUS`, `TTS_SYNTHESIZE`, `TTS_AUDIO_CHUNK`, `TTS_STOP_CLEAR`, `PLAYBACK_STARTED`, `SENTENCE_PLAYED`, `PLAYBACK_FINISHED`, `PLAYBACK_LOUDNESS`, `BARGE_IN_TRIGGERED`, `AVATAR_EXPRESSION`, `MEMORY_COMMAND`, `MEMORY_UPDATED`, `AUTOMATION_CONFIRM_REQUEST`, `AUTOMATION_CONFIRM_RESPONSE`, `AUTOMATION_CONFIRM_CLEAR`, `WHATSAPP_LOCAL_ATTACHMENT`, `AGENT_PROGRESS`, `AGENT_EMERGENCY_STOP`, `SETTINGS_UPDATED`, `RAM_WARNING`, and `SHUTDOWN`.
 
`StateMachine` begins in `IDLE`. Normal voice flow is `IDLE/PAUSED -> LISTENING -> THINKING -> SPEAKING -> LISTENING`; pause, stop, cancellation, or barge-in may lead to `PAUSED`, `IDLE`, or `INTERRUPTED`. Reject illegal transitions explicitly; shutdown must stop capture, close playback, cancel active HTTP streams, and join/terminate workers cleanly.
 
<!--fx-->
<p align="center"><b>◢◤ STATE MACHINE ◥◣</b><br><sub>Normal voice flow plus the PAUSED / IDLE / INTERRUPTED exits; illegal transitions are rejected explicitly</sub></p>
 
```mermaid
%%{init: {"theme":"base","themeVariables":{"primaryColor":"#2a0536","primaryTextColor":"#ffe6fa","primaryBorderColor":"#ff2bd6","lineColor":"#ff2bd6","secondaryColor":"#3a0ca3","tertiaryColor":"#0d0221","clusterBkg":"#14031f","clusterBorder":"#ff2bd6","edgeLabelBackground":"#0d0221","textColor":"#ffe6fa","titleColor":"#ff8be6","fontFamily":"Fira Code, Consolas, monospace","actorBkg":"#2a0536","actorBorder":"#ff2bd6","actorTextColor":"#ffe6fa","actorLineColor":"#b5179e","signalColor":"#ff2bd6","signalTextColor":"#ffe6fa","noteBkgColor":"#0d0221","noteTextColor":"#2de2e6","noteBorderColor":"#2de2e6","labelBoxBkgColor":"#2a0536","labelBoxBorderColor":"#ff2bd6","labelTextColor":"#ffe6fa","loopTextColor":"#ffe6fa","activationBkgColor":"#7a1fa2","activationBorderColor":"#ff2bd6","sequenceNumberColor":"#0d0221","stateBkg":"#2a0536","stateLabelColor":"#ffe6fa","transitionColor":"#ff2bd6","transitionLabelColor":"#ff8be6","specialStateColor":"#2de2e6"}}}%%
stateDiagram-v2
  [*] --> IDLE
  IDLE --> LISTENING: start listening
  PAUSED --> LISTENING: resume
  LISTENING --> THINKING: utterance ready
  THINKING --> SPEAKING: response
  SPEAKING --> LISTENING: playback finished
  LISTENING --> PAUSED: pause
  LISTENING --> IDLE: stop
  THINKING --> INTERRUPTED: cancel
  SPEAKING --> INTERRUPTED: barge-in
```
<!--/fx-->
 
### Configuration reference
 
`LaxConfig` loads `lax/config.toml`, then recursively overlays `lax/config.local.toml`. Relative paths resolve from the project root. The following public defaults are part of the runtime contract:
 
| Section | Important keys and defaults |
|---|---|
| `[app]` | `log_dir=data/logs`; log rotation `5242880` bytes, `3` backups; process RSS warning/limit `1280/1480 MB`; free-RAM warning/critical `350/200 MB`; idle polling `50 ms`; listening/speaking watchdogs `20/35 s`. |
| `[personalization]` | Public name/greeting/terms are placeholders; resolve to a neutral user/friend fallback until overridden locally. |
| `[llm]` | `provider_mode=cloud`; `enable_local_fallback=false`; local server loopback `127.0.0.1:8080`; context `1536`; `2` threads; request timeout `45 s`; max response `160` tokens. |
| `[cloud_llm]` | Endpoint/key variable names `LAX_CLOUD_ENDPOINT` / `LAX_CLOUD_API_KEY`; remote HTTPS required; TLS verification enabled; connect/read timeouts `4/35 s`; `2` retries; context `4096`; max response `320` tokens. |
| `[agent]` | Enabled; at most `5` steps; per-step timeout `20 s`; one retry per step; local fallback planning disabled. |
| `[audio]` | `16000 Hz`, mono, `30 ms` frames; no auto-listen; `half_duplex` echo guard, `350 ms` TTS cooldown; barge-in/headphone mode off; resampling/stereo-to-mono enabled; bounded frame queue `250`. |
| `[vad]` | Silero path `models/sherpa/silero_vad.onnx`; threshold `0.50`; silence/speech minima `0.70/0.12 s`; `320 ms` pre-roll; max utterance `25 s`; window `512`. |
| `[speaker]` | Disabled; optional WeSpeaker model under `models/sherpa/`; cosine threshold `0.60`; `5..10` enrollment phrases. |
| `[asr]` | `whisper_base_en_int8`; lazy load; default Whisper directory `models/asr/faster-whisper-base.en`; `2` threads; beam `3`; chunk `160 ms`; local phrase/name hints. |
| `[tts]` | `piper_amy_int8`; lazy load; `2` threads; Piper path `models/piper/en_US-amy-medium.onnx`; `22050 Hz`; optional Supertonic path under `models/tts/`. |
| `[persona]` | Default `personal_companion`; prompts under `lax/brain/prompts`; neutral pronouns; AI disclosure enabled; `3` sticky serious turns. |
| `[emotion]` | Optional classifiers under `models/emotion/`; speech/text weights `0.45/0.55`; dominant threshold `0.42`. |
| `[memory]` | Database `data/memory/lax_memory.sqlite3`; optional MiniLM under `models/memory/`; `8` short-term turns; `4` injected memories; consolidation after `180 s` idle and at least `6` rows. |
| `[automation]` | Enabled; allowlist `lax/automation/allowlist.json`; confirmation for risky actions; sensitive/WhatsApp sends require verified voice or trusted local GUI confirmation; file search max `2500`, read max `32768` bytes. |
| `[browser]` | Visible Edge; profile `data/browser_profile/edge_lax`; startup/action/navigation timeouts `25/12/30 s`; low-memory args enabled. |
| `[whatsapp]` | Enabled; web URL `https://web.whatsapp.com/`; confirmation/login/verification timeouts `45/120/10 s`; duplicate cooldown `120 s`; max message `2000` characters; max attachment `32 MB`. |
| `[gui]` | Window `980x680`, `24 FPS`; assets `lax/gui/assets`; animation timing is configurable. |
 
The TOML file also contains secondary thresholds, model filenames, model-generation parameters, and phrase hints. A compatible implementation must preserve the defaults in that file or document any intentional change. Never move real credentials, names, contact aliases, name hints, browser profiles, or voiceprints into public configuration.
 
### Persistent data contract
 
SQLite is created at the configured `memory.db_path`; use WAL mode, `synchronous=NORMAL`, and foreign keys. `memories` has:
 
| Column | Meaning |
|---|---|
| `id INTEGER PRIMARY KEY AUTOINCREMENT` | Stable memory identifier |
| `category TEXT NOT NULL DEFAULT 'general'` | Memory category |
| `content TEXT NOT NULL` | Stored fact/preference |
| `importance REAL NOT NULL DEFAULT 0.5` | Ranking weight |
| `embedding_blob BLOB` | Optional serialized embedding |
| `created_at REAL NOT NULL`, `last_accessed_at REAL NOT NULL` | Unix timestamps |
| `access_count INTEGER NOT NULL DEFAULT 0` | Retrieval-use count |
| `is_deleted INTEGER NOT NULL DEFAULT 0` | Deletion/status flag |
 
`memories_fts` is an FTS5 external-content index over `memories.content` and `category`, keyed by `memories.id`; insert/update/delete triggers keep it synchronized. `chat_history` contains `id`, `role`, `message`, `emotion` (default `neutral`), `consolidated` (default `0`), and Unix `created_at`. Forget/correction behavior must also remove matching chat-history text so deleted facts are not immediately re-consolidated.
 
### LLM and gateway protocol
 
The cloud client reads the configured endpoint and Bearer key from environment variables. It performs `GET /health` and sends OpenAI-compatible `POST /v1/chat/completions`; streamed responses are Server-Sent Events. Use verified HTTPS for non-loopback endpoints, reject missing/invalid credentials explicitly, and stop retrying immediately on HTTP 401/403. Cancellation is per request: close that request's active response/socket without cancelling unrelated turns.
 
Structured tool output has the form `{"tool": string, "args": object}` with no extra top-level fields. A plan has `goal_summary`, `requires_tools`, and `steps`; each step has `tool`, `args`, and optional `reason`; a plan may also include `direct_response`. Validate schema, step count, tool name, arguments, allowlist, and confirmation policy locally before any action. Model output alone never authorizes an operation.
 
The server-side gateway must expose the health endpoint and compatible chat-completions endpoint, require `Authorization: Bearer <token>`, use constant-time token comparison, bind its internal llama.cpp server to loopback, and require TLS at the public boundary. The model process and gateway are separate from the Windows desktop application.
 
### Automation and web-inspector boundary
 
Automation proposals are parsed by deterministic rules first; structured LLM planning is a fallback, not an authorization mechanism. The implementation must reject negative/hypothetical instructions, unknown tools, malformed arguments, disallowed apps/sites, path traversal, protected files, unsafe redirects, and expired or altered confirmations. WhatsApp send confirmation is bound to the selected recipient, phone (when present), message, and attachment; an ambiguous contact must be resolved before a separate send confirmation.
 
The optional Express inspector exposes:
 
* `GET /api/lax/files` — reads only the server's fixed `LAX_FILES` allowlist and blocks secrets, local configuration, keys, voiceprints, journals, and browser profiles.
* `GET /api/lax/manifest` — returns the model manifest plus disk-presence and default-runtime status for each model.
 
It binds to `127.0.0.1:3000` by default. It enforces same-origin/loopback checks and optionally checks `LAX_INSPECTOR_TOKEN`; do not expose it to a public interface. The Vite static preview alone does not provide these Express API routes.
 
### Minimum acceptance tests for a compatible rebuild
 
1. Parse baseline and local TOML; prove nested overrides do not mutate the base and placeholder names resolve neutrally.
2. Reject illegal state transitions, and verify microphone capture remains stopped until explicit start.
3. Verify bounded queues, self-describing PCM payloads, interruption queue draining, sentence-to-turn accounting, and clean worker shutdown.
4. Mock local/cloud providers: verify cloud-only never starts local llama.cpp, hybrid starts fallback only when allowed, TLS/credentials are enforced, SSE sentences stream, and cancellation is request-isolated.
5. Create a temporary SQLite database; verify FTS insert/update/delete, duplicate memory upsert, retrieval metadata, consolidation, and forget/correction purging chat history.
6. Test policy failures before side effects: unknown tools, negated/hypothetical commands, path traversal, unsafe URL/redirects, missing confirmation, tampered/expired WhatsApp confirmation, and duplicate-send protection.
7. Mock browser, WhatsApp, microphone, ASR, and TTS dependencies; do not use real contacts or send live messages in automated tests.
8. Run the Python unittest and Ruff commands in section 15; separately build/type-check the optional web component when Node dependencies are installed.
 
<!--fx-->
<div align="center">
<img src="https://capsule-render.vercel.app/api?type=waving&section=footer&height=170&color=0:ff2bd6,45:b5179e,100:0d0221&reversal=true" width="100%" alt="">
</div>
<!--/fx-->
 
