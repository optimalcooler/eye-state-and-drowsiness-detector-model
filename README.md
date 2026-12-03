<div align="center">

# 🛡️ SENTINEL AI // DRIVER VIGILANCE GUARDIAN
### *Next-Generation Autonomous Driver Monitoring System (DMS) & Neuro-Distraction Shield*

[![Python Version](https://img.shields.io/badge/Python-3.11-blue.svg?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x%20ConvNeXt--Tiny%20%7C%20ResNet--18-EE4C2C.svg?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![MediaPipe](https://img.shields.io/badge/MediaPipe-468--Point%20FaceMesh-00C7B7.svg?logo=google&logoColor=white)](https://developers.google.com/mediapipe)
[![PySide6](https://img.shields.io/badge/UI-PySide6%20Qt%20Cyber--HUD-41CD52.svg?logo=qt&logoColor=white)](https://wiki.qt.io/Qt_for_Python)
[![OpenCV](https://img.shields.io/badge/OpenCV-Real--Time%20CV-5C3EE8.svg?logo=opencv&logoColor=white)](https://opencv.org/)
[![Euro NCAP Aligned](https://img.shields.io/badge/Euro%20NCAP-DMS%20Standard-success.svg)](https://www.euroncap.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

<p align="center">
  <b>A real-time, zero-latency desktop co-pilot engineered to eradicate driver fatigue, micro-sleep, and off-road distractions using an asynchronous dual-engine neural pipeline and a futuristic liquid-chrome avionics HUD.</b>
</p>

</div>

---

## ⚡ Executive Summary

**Sentinel AI** is an automotive-inspired Driver Monitoring System (DMS) aligned with modern active safety guidelines (Euro NCAP / NHTSA). By fusing **high-frequency geometric landmark analysis (MediaPipe 468-point FaceMesh)** with an **asynchronously decoupled deep convolutional neural network (ConvNeXt-Tiny primary backbone with automatic model-aware ResNet-18 fallback)**, Sentinel AI combines real-time responsiveness with bilateral closure confirmation and temporal debouncing.

The system features an avionic **Liquid-Chrome Cyber-HUD** built on PySide6 with custom vector painting and cognitive ergonomics to convey immediate, actionable alerts without startling or overloading the driver.

---

## 🧠 Dual-Stage Neural Architecture

Traditional fatigue detection systems suffer from a dilemma: landmark algorithms can jitter on squinting or rapid head movement, while deep CNNs are too computationally heavy to run synchronously on every webcam frame without dragging the UI down to single-digit FPS. 

Sentinel AI resolves this with a **decoupled dual-tier pipeline**:

```mermaid
graph TD
    A[Webcam 30 FPS Ingestion] --> B[Mirror Flip & Aspect-Preserving Scale]
    B --> C[MediaPipe 468-pt FaceMesh]
    
    subgraph Stage 1: Ultra-Fast Geometric Pipeline
        C --> D[Bilateral EAR + Auto-Calibration]
        C --> E[2D Geometric Head Pose Estimator]
        D --> F[3-Frame Grace + Time-Weighted PERCLOS]
        E --> G[Gaze Vector & Mirror Check Zone]
    end
    
    subgraph Stage 2: Asynchronous ConvNeXt-Tiny Deep Vision Verifier
        C -.->|Decoupled Worker Queue| H[Grayscale CLAHE Crop & Normalization]
        H --> I[PyTorch ConvNeXt-Tiny / ResNet-18 Inference]
        I -.->|TTL-Stamped Async Update| J[Weighted Fusion + Hysteresis]
    end
    
    F --> K{Bilateral Closure >= 2.00s or PERCLOS > 35%?}
    G --> L{Off-Road Duration >= 1.80s?}
    
    K -->|YES| M[🚨 CRITICAL ACOUSTIC WARBLE ALARM]
    L -->|YES| M
    K -->|NO: <2.0s| N[Calm Indicator / Blink Tracker]
    G -->|0.4s - 1.8s| O[🟢 SAFE MIRROR CHECK ZONE]
```

### 1. Stage 1: High-Rate Geometric & Optical Iris Gaze Tracker (30+ FPS)
- **Eye Aspect Ratio (EAR) with Auto-Calibration**: Computes the 2D Euclidean distance ratio across 6 canonical orbital landmarks per eye, auto-calibrating each user's open-eye baseline during the first 12 seconds of forward tracking (`threshold = clip(0.65 * open_ear_p70, 0.15, 0.28)`):
  $$\text{EAR} = \frac{\|p_2 - p_6\| + \|p_3 - p_5\|}{2 \|p_1 - p_4\|}$$
- **Real-Time Optical Iris Gaze Vector Tracking**: Tracks iris coordinates relative to inner/outer canthi and eyelid boundaries (normalized to $[-1.0, +1.0]$ with time-constant EMA smoothing). Automatically suppresses gaze updates while eyelids are closed so eyelid closure never triggers a false eye-distraction alarm.
- **3-Frame Grace & Face-Loss Escalation**: Bridges brief 1–3 frame landmark dropouts without biasing PERCLOS upward, and preserves/escalates active drowsiness alarms (`FACE_LOST_WHILE_DROWSY`) if tracking is lost during a head slump.
- **Micro-Sleep Trigger**: A continuous bilateral eye closure lasting **$\ge 2.00$ seconds** or time-weighted 60s PERCLOS $> 35\%$ (after a 30s warm-up window, with `< 28%` hysteresis and 30s cooldown) triggers Level-3 emergency alerts.

### 2. Stage 2: Deep Vision Backbone (ConvNeXt-Tiny & ResNet-18 Fallback)
- **ConvNeXt-Tiny Vision Backbone**: Powered by modern $7\times 7$ depthwise convolutions and inverted bottleneck blocks, achieving **98.29% subject-disjoint test accuracy**, **99.17% Close-Eyes recall**, and **0.9988 ROC-AUC** across completely unseen test subjects on MRL Eye IR crops.
- **MRL-Aligned Runtime Preprocessing**: Runtime webcam eye crops are tightened (`pad_scale=0.22`) and passed through grayscale + CLAHE normalization (`preprocess_eye_crop`) to reduce the domain gap between laptop RGB webcams and the grayscale IR MRL training data.
- **Hardware Acceleration & TTL Freshness**: Runs asynchronously with FP16 mixed precision on NVIDIA GPUs (**3.15 ms/sample** batched FP16 on RTX 5060; **25.05 ms/frame** batch=1 on CPU). Predictions expire after 250 ms (`prob_ttl_sec`) and reset on face loss so stale probabilities never linger.
- **Model-Aware ResNet-18 Fallback**: Because `drowsiness_model_convnext.pth` (>100 MB) is excluded via `.gitignore`, fresh clones automatically load the included `drowsiness_model.pth` ResNet-18 checkpoint with automatic class-index mapping (`closed_idx=0` for ConvNeXt, `closed_idx=1` for ResNet-18). If neither file is present, the engine refuses to run random weights and runs safely in EAR-only mode.

---

## 🚘 Intelligent Mirror-Check vs. Distraction Engine

A common flaw in driver monitoring systems is sounding false alarms when the driver glances at the rearview or side mirrors. Sentinel AI separates horizontal mirror checks from downward phone glances using **temporal gaze & 2D geometric head-pose heuristics**:

| Driver Action | Geometric Heuristic / Gaze Condition | Duration Window | System Response |
| :--- | :--- | :--- | :--- |
| **Normal Forward Driving** | Centered head & forward iris gaze | Continuous | `🟢 ROAD AHEAD` — Maximum Vigilance |
| **Mirror Inspection** | Horizontal glance ($\|\text{yaw}\| > 28^\circ$ or $\|\text{gaze}_h\| > 0.38$) | **$0.40\text{s} - 1.80\text{s}$** | `🟡 MIRROR CHECK` — Safe glance feedback, **0 alarms** |
| **Downward Glance (Phone)** | Downward pitch ($> 22^\circ$) or downward iris ($\text{gaze}_v > 0.45$) | **$0.40\text{s} - 1.80\text{s}$** | `🟠 LOOKING DOWN (PHONE)` — Visual caution |
| **Off-Road Distraction** | Any sustained look-away (head or eyes) | **$\ge 1.80\text{s}$** | `🔴 DISTRACTION ALARM` — Warning tone & visual pulse |
| **Micro-Sleep Episode** | Bilateral weighted EAR+CNN closure | **$\ge 2.00\text{s}$** (or PERCLOS $> 35\%$) | `🚨 DANGER: FATIGUE CRITICAL` — Continuous acoustic warble |

> [!NOTE]
> **Euro NCAP / NHTSA Guidelines**: Safe off-road glances for driving mirrors range between 0.5s to 1.5s. Sentinel AI sets the distraction threshold at **1.80 seconds**, ensuring safe driving glances never trigger nuisance warnings.

---

## 🎨 Liquid Chrome Futuristic Cyber-HUD

Designed following cognitive psychology principles to minimize stress and maximize situational awareness:

```
┌────────────────────────────────────────────────────────────────────────────────────────────────┐
│  SENTINEL // DRIVER MONITOR   [ ◉ ROAD AHEAD ]    CAM: 30 FPS    FACEMESH + ASYNC CNN        │
├──────────────────────────────────────────────────────┬─────────────────────────────────────────┤
│                                                      │  VIGILANCE CORE                         │
│                  LIVE CAMERA FEED                    │      ╭──────────────╮                   │
│                                                      │     │    98.4 %     │  [ OPTIMAL ]      │
│     [  (·)  ]                 [  (·)  ]              │      ╰──────────────╯                   │
│     L-RETICLE                 R-RETICLE              ├─────────────────────────────────────────┤
│                                                      │  EMERGENCY COUNTDOWN                    │
│                                                      │      ╭──────────────╮                   │
│             + LASER SCANNER +                        │     │    2.00 s     │  [ STANDBY ]      │
│                                                      │      ╰──────────────╯                   │
│                                                      ├─────────────────────────────────────────┤
│          [ 2D HEAD ATTITUDE INDICATOR ]              │  FATIGUE SCORE WAVEFORM                 │
│                                                      │   /\    /\      /\    /\   [ NOMINAL ]  │
│  [◀ L-MIRROR] ────── [ ◉ ROAD AHEAD ] ────── [ R-MIRROR ▶]    │  /  \  /  \    /  \  /  \               │
├──────────────────────────────────────────────────────┴─────────────────────────────────────────┤
│  SESSION: 01:24:18  │  TOTAL BLINKS: 412  │  MICROSLEEPS: 0  │  STATUS: NOMINAL              │
└────────────────────────────────────────────────────────────────────────────────────────────────┘
```

- **Specular Chrome Reticles**: Active orbital target reticles lock onto left and right eyes with real-time EAR meters.
- **Avionic Road Tape**: Top-mounted horizontal gaze compass shows real-time glance angles between `L-MIRROR`, `ROAD AHEAD`, and `R-MIRROR`.
- **Reactor Vigilance Gauge**: Polished chrome circular core with a multi-stop metallic gradient displaying real-time alertness (0–100%).
- **Acoustic Synthesizer Daemon**: Single-thread Windows `winsound` kernel synthesizer with instant warble modulation (2600 Hz ⇄ 3200 Hz) and PortAudio fallback, running completely asynchronously without blocking the UI thread.

---

## 📊 Dataset & Model Specifications

The eye verification classifier is trained on the **MRL Infrared Eye Images Dataset**:

- **Total Images**: 84,898 infrared images across 37 diverse human subjects.
- **Sensor Conditions**: Captured across multiple optical sensors under variable illumination and night-vision IR conditions.
- **Labels**: Binary classification — `Awake` (Open) vs. `Sleepy` (Closed).

### Subject-Independent Dataset Partitioning (Zero-Leakage):
To prevent data contamination where a neural network memorizes individual driver facial features rather than eyelid biomechanics, all 84,898 images across 37 subjects were partitioned with **zero subject overlap** (`split_manifest.json`):

| Partition | Unique Subjects | Open-Eyes (Awake) | Close-Eyes (Sleepy) | Total Images |
| :--- | :--- | :--- | :--- | :--- |
| **Train Set** | 25 subjects (`s0001`–`s0037` disjoint) | 28,625 | 26,705 | 55,330 |
| **Validation Set** | 6 subjects | 11,023 | 8,616 | 19,639 |
| **Test Set** | 6 unseen subjects (`s0005`, `s0009`, `s0017`, `s0018`, `s0025`, `s0026`) | 3,304 | 6,625 | 9,929 |
| **Total** | **37 Unique Subjects** | **42,952** | **41,946** | **84,898** |

### Original Dataset Resources & Preparation:
- **Original MRL Eye Dataset**: [Download MRL Eye Dataset](http://mrl.cs.vsb.cz/data/eyedataset/mrlEyes_2018_01.zip)
- **Pupil Annotations**: [Download Pupil Annotations](http://mrl.cs.vsb.cz/data/eyedataset/pupil.txt)
- **Author Reference**: [Radovan Fusek, MRL Laboratory](http://mrl.cs.vsb.cz//people/fusek/)
- **Folder Prep for `split_mrl.py`**: The MRL zip extracts to `mrlEyes_2018_01/sXXXX/*.png`. Sort images by the 5th underscore-delimited field (`filename.split('_')[4]` — `0` = closed, `1` = open) into `data/mrl/Close-Eyes/` and `data/mrl/Open-Eyes/`, then run `python split_mrl.py` to generate the zero-overlap `data/mrl_clean/{train,val,test}` splits.

---

## 🏆 Empirical Benchmarks & Real-World Validation

### 1. Subject-Disjoint Test Benchmark (ConvNeXt-Tiny)

Evaluated on 9,929 test images from subjects **completely isolated** from the training distribution:

```text
2x2 Confusion Matrix ([[TN, FP], [FN, TP]]):
[[ 3,189,    115 ],
 [    55,  6,570 ]]
```

*(Positive Class = `Close-Eyes` (0), Negative Class = `Open-Eyes` (1))*

| Metric | Score | Industrial Context / Analysis |
| :--- | :--- | :--- |
| **Overall Test Accuracy** | **`98.29%`** | Evaluated on 9,929 images across 6 never-before-seen subjects. |
| **Precision (Close-Eyes)** | **`98.28%`** | $\frac{6,570}{6,570 + 115}$ — 3.48% false positive rate on open eyes (96.52% specificity). |
| **Recall (Close-Eyes)** | **`99.17%`** | $\frac{6,570}{6,570 + 55}$ — Catches 99.17% of true closed eyes (F1 = **`0.9872`**, ROC-AUC = **`0.9988`**). |
| **GPU Batched Latency (FP16)** | **`3.15 ms`** | Measured on NVIDIA RTX 5060 Laptop GPU (`evaluate_metrics.py`, `batch_size=128`). |
| **CPU Latency (Batch Size = 1)** | **`25.05 ms`** | **`39.9 FPS`** throughput on standard laptop CPU across 500 timed passes (real-time capable without GPU). |

> [!NOTE]
> These offline accuracy metrics measure performance on tight, grayscale infrared MRL crops. Live RGB webcam accuracy depends on lighting, framing, and glasses; use the RGB Sanity Mode (`r`) in `test_rgb_webcam.py` to verify accuracy on your specific camera.

#### Per-Subject Recall Breakdown on Unseen Subjects:
| Subject ID | Total Close Images | Correctly Detected | Recall (`Close-Eyes`) |
| :--- | :--- | :--- | :--- |
| **`s0005`** | 708 | 697 | **98.45%** |
| **`s0009`** | 363 | 355 | **97.80%** |
| **`s0017`** | 1,319 | 1,319 | **100.00%** |
| **`s0018`** | 3,689 | 3,665 | **99.35%** |
| **`s0025`** | 137 | 132 | **96.35%** |
| **`s0026`** | 409 | 402 | **98.29%** |
| **Aggregate** | **6,625** | **6,570** | **99.17%** |

---

### 2. 10-Minute Awake Session Benchmark (Live Webcam Validation)

To rigorously validate the **Temporal Debouncing Engine** under real working conditions, an active **10-minute continuous live webcam session** was conducted via `test_rgb_webcam.py` during normal computer work:

```text
===========================================================================
10-MINUTE AWAKE SESSION BENCHMARK COMPLETE
===========================================================================
Total Duration:        600.0s (10m 00s)
Total Frames Analyzed: 6,313
Debounced ALARM Count: 0 event(s)
Max 60s PERCLOS:       16.7%
Longest Eye Closure:   0.21s
Verdict:               PERFECT (Zero false alarms during normal awake work)
===========================================================================
```

#### Operational Insights:
- **Zero False Alarms ($0\text{ events}$ — Specificity Check)**: Across **6,313 live RGB frames** (~10.5 FPS prior to the downscale/FP16 optimization), bilateral confirmation (`is_left_drowsy and is_right_drowsy`) produced zero false alerts during normal work.
- **Natural Blink Isolation**: Longest observed natural closure was **$0.21\text{s}$**, well beneath the **$2.00\text{s}$** micro-sleep alarm threshold.
- **Controlled Rolling PERCLOS**: Rolling 60-second PERCLOS peaked at **$16.7\%$**, well below the **$35.0\%$** sustained drowsiness threshold.
- **Recommended Companion Sensitivity Test**: Because an awake-only session measures specificity (false alarms) rather than sensitivity (missed microsleeps), pair it with deliberate 2.0s–3.0s eye-closure trials to confirm timely alarm triggering on your camera.

---

### 3. Interactive Calibration / RGB Sanity Mode (Press `r`)
`test_rgb_webcam.py` features an interactive, keyboard-driven calibration protocol:
- **Step 1 (Open Eyes)**: Press `r` then `o` to capture and classify 100 consecutive open-eye frames.
- **Step 2 (Closed Eyes)**: Press `c` to capture and classify 100 consecutive closed-eye frames.
- **Instant Live Verification**: Outputs a live $2\times 2$ Confusion Matrix and RGB Sanity Accuracy directly on the HUD and console, allowing instant validation in any lighting or camera setup.

---

## 🔮 System Evolution & Next-Gen DMS Architecture

To advance beyond static frame classification and meet production Tier-1 automotive and Euro NCAP 2026+ active safety protocols, Sentinel AI implements an industrial multi-factor fatigue scoring framework and roadmap:

### 1. Composite Driver Fatigue Score (Industrial DMS Formula)

Relying solely on immediate eye closure is insufficient for early accident prevention. Drowsiness progresses through distinct physiological stages: yawning, increased blink duration, reduced saccadic velocity, and head nodding.

Sentinel AI combines multiple weighted indicators into a single continuous 0–100 **Composite Fatigue Index**:

$$\text{Fatigue Index} = w_1 \cdot \text{PERCLOS} + w_2 \cdot \text{Yawn Frequency (MAR)} + w_3 \cdot \text{Head Droop Events} + w_4 \cdot \text{Closure Duration} + w_5 \cdot \text{Distraction Offset}$$

#### Multi-Tier Alert Escalation:
- **🟢 Alert Tier (Score 0–39)**: Normal driving state. Gaze focused on road, natural blink rate (12–20/min). Ambient chrome HUD signals nominal status.
- **🟡 Moderate Fatigue Tier (Score 40–69)**: Early drowsiness detected via frequent yawning ($\text{MAR} > 0.58$ sustained $> 1.8\text{s}$) or rising PERCLOS ($> 15\%$). Triggers an amber `☕ REST ADVISORY` coffee cup alert and subtle audio chime, prompting the driver to plan a stop *before* micro-sleep occurs.
- **🔴 Critical Emergency Tier (Score 70–100)**: Active micro-sleep (bilateral closure $\ge 2.00\text{s}$ or PERCLOS $> 35\%$), prolonged off-road distraction ($\ge 1.80\text{s}$), or sustained face loss following drowsiness (`FACE_LOST_WHILE_DROWSY`). Activates the high-priority dual-tone acoustic warble siren (2600 Hz ⇄ 3200 Hz) and crimson flashing hazard strobe.

---

### 2. Real-Time Geometric Landmark Modeling
- **EAR (Eye Aspect Ratio)**:
  $$\text{EAR} = \frac{\|p_2 - p_6\| + \|p_3 - p_5\|}{2 \cdot \|p_1 - p_4\|}$$
  Distinguishes natural eye blinks (100–300 ms) from micro-sleeps (bilateral closure $\ge 2.00\text{s}$).
- **MAR (Mouth Aspect Ratio)**:
  $$\text{MAR} = \frac{\|p_{13} - p_{14}\| + \|p_{82} - p_{87}\| + \|p_{312} - p_{317}\|}{2 \cdot \|p_{61} - p_{291}\|}$$
  Tracks inner lip vertical aperture against mouth width to log yawn frequency and duration ($\text{MAR} > 0.58$ for $> 1.8\text{s}$).
- **PERCLOS (% of Eye Closure)**:
  Time-weighted percentage of closed-eye time over a rolling 60-second monotonic window (with 30s minimum warm-up coverage). Triggers sustained drowsiness alert above $35\%$ with hysteresis (`< 28%` clear) and 30s re-arm cooldown.
- **Head Droop & Nodding**:
  Estimates head pitch/yaw/roll from 2D facial landmark geometry (nose-to-eye-center ratio relative to chin). Forward drooping ($\text{pitch} > 22^\circ$ for $\ge 1.2\text{s}$, counted once per droop episode) identifies physical micro-sleep head drops.

---

### 3. Future Roadmap: Deep Learning Sequence Models & Pretrained Benchmarks

| Model Architecture | Task | Strengths |
| :--- | :--- | :--- |
| **MobileNetV4 / FastViT + Bi-LSTM / GRU** | Temporal sequence classification on 16–32 consecutive frame crops | Captures dynamic patterns (gradual eyelid drooping, yawning micro-expressions) rather than single-frame snapshots. 4x–6x faster on CPU/NPU than standard ResNets. |
| **YOLOv8-Face / YOLOv11n** | Object detection for eye & mouth states | Predicts bounding boxes for `eyes_open`, `eyes_closed`, `yawning`, `normal`. Extremely fast on NVIDIA RTX GPUs via TensorRT / ONNX. |
| **Pretrained Benchmark Fine-Tuning** | Multi-condition transfer learning | Trained on multi-condition benchmark datasets: **NTHU-DDD** (National Tsing Hua University Drowsiness Dataset), **YawDD** (Yawning Detection Dataset), and **RLDD** (Real-life Drowsiness Dataset). |

---

## 🚀 Quick Start

### 1. Prerequisites
- **Python 3.11** (tested with `mediapipe==0.10.9`, which provides the `mp.solutions.face_mesh` API)
- Standard RGB or Infrared USB Webcam
- Windows 10/11, macOS, or Linux
- Install **only** `opencv-python` (avoid installing `opencv-contrib-python` alongside it to prevent `cv2` package conflicts)

### 2. Clone the Repository
```bash
git clone https://github.com/optimalcooler/drowsiness-detector-model.git
cd drowsiness-detector-model
```

### 3. Create a Virtual Environment & Install Dependencies
```bash
# Create virtual environment
python -m venv .venv

# Activate on Windows
.\.venv\Scripts\activate

# Activate on Linux/macOS
# source .venv/bin/activate

# Install requirements
pip install -r requirements.txt
```

### 4. Launch Sentinel AI (Liquid-Chrome Cyber-HUD)
```bash
# Launch the main Cyber-HUD application
python yolo.py
```
*(Alternatively: `python sentinel_ui.py`)*

### 5. Launch Real-Time RGB Webcam Testing & Live Benchmarking
```bash
# Run real-time ConvNeXt-Tiny webcam detector with debouncing & evaluation modes
python test_rgb_webcam.py
```
- Press **`r`**: Calibration / RGB Sanity Mode (captures 100 open + 100 closed frames $\to$ outputs $2\times 2$ Confusion Matrix & Accuracy).
- Press **`s`**: Toggle 10-Minute Awake Session Mode (tracks debounced alarm events over 600 seconds).
- Press **`q`** or **`ESC`**: Exit cleanly.

### 6. Train or Re-Evaluate ConvNeXt-Tiny (Subject-Disjoint)
```bash
# Evaluate best checkpoint on unseen test subjects (s0005, s0009, s0017, s0018, s0025, s0026)
python train_enhanced.py --eval_only

# Or run full 3-epoch retraining on clean splits with FP16 AMP
python train_enhanced.py --epochs 3
```

---

## 📁 Repository Directory Structure

```text
drowsiness-detector-model/
├── drowsiness_model.pth          # Included ResNet-18 fallback weights (~42.7 MB, classes: awake/sleepy)
├── drowsiness_model_convnext.pth # Local ConvNeXt-Tiny weights (gitignored >100 MB; train via train_enhanced.py)
├── test_rgb_webcam.py            # Live webcam tester: temporal debouncing, RGB sanity mode & 10-min benchmark
├── train_enhanced.py             # ConvNeXt-Tiny pipeline (AMP FP16, confusion matrix & latency profiling)
├── split_mrl.py                  # Subject-independent dataset partitioning utility (zero overlap)
├── split_manifest.json           # Train / Validation / Test subject assignment record
├── evaluate_metrics.py           # Subject-disjoint metrics & plot generator (confusion_matrix.png, roc_curve.png)
├── sentinel_engine.py            # Core engine: FaceMesh + bilateral ConvNeXt/ResNet + PERCLOS + audio daemon
├── sentinel_ui.py                # Futuristic Liquid-Chrome PySide6 avionic HUD interface
├── yolo.py                       # Main application launcher
├── train.py                      # Legacy ResNet-18 training script
├── split_data.py                 # Legacy random split utility (superseded by split_mrl.py)
├── get_info.py                   # Dataset inspection & metadata utility
├── requirements.txt              # Pinned production dependencies
├── labels.txt                    # Legacy ResNet-18 class labels (awake/sleepy)
├── README.md                     # System documentation
└── .gitignore                    # Excludes virtual environments, datasets, cache, and >100MB weights
```

---

## ⚙️ Key Technical Features

- **Zero-Backpressure Frame Loop**: Uses a `gui_busy` atomic semaphore preventing frame queuing so video never lags behind real time.
- **SIMD Image Processing**: Replaced slow PIL/PyTorch conversions with native C++ OpenCV SIMD operations for crop and normalization.
- **Fail-Safe Audio Engine**: Dedicated thread running hardware `winsound.Beep` on Windows with zero thread-creation overhead and non-blocking operation.
- **Mirror Alignment Logic**: Explicit horizontal landmark inversion so winking your left eye moves the left eye reticle on screen naturally.

---

## 📜 License & Citation

This project is open-source under the **MIT License**.

If you use this model or system in your research or project, please cite:
```bibtex
@article{fusek2018mrl,
  title={MRL Eye Dataset for Drowsiness and Eye State Detection},
  author={Fusek, Radovan},
  journal={VSB - Technical University of Ostrava},
  year={2018}
}
```
