<div align="center">

# 🛡️ SENTINEL AI // DRIVER VIGILANCE GUARDIAN
### *Next-Generation Autonomous Driver Monitoring System (DMS) & Neuro-Distraction Shield*

[![Python Version](https://img.shields.io/badge/Python-3.10%2B-blue.svg?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x%20ResNet--18-EE4C2C.svg?logo=pytorch&logoColor=white)](https://pytorch.org/)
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

**Sentinel AI** is an advanced automotive Driver Monitoring System (DMS) built to meet and exceed modern active safety standards (Euro NCAP / NHTSA). By fusing **high-frequency geometric landmark analysis (MediaPipe 468-point FaceMesh)** with an **asynchronously decoupled deep convolutional neural network (fine-tuned ResNet-18)**, Sentinel AI achieves micro-sleep detection accuracy while eliminating camera lag and false alarms.

The system features an avionic **Liquid-Chrome Cyber-HUD** built on PySide6 with custom vector painting and cognitive ergonomics to convey immediate, actionable alerts without startling or overloading the driver.

---

## 🧠 Dual-Stage Neural Architecture

Traditional fatigue detection systems suffer from a dilemma: landmark algorithms can jitter on squinting or rapid head movement, while deep CNNs are too computationally heavy to run synchronously on every webcam frame without dragging the UI down to single-digit FPS. 

Sentinel AI resolves this with a **decoupled dual-tier pipeline**:

```mermaid
graph TD
    A[Webcam 30 FPS Ingestion] --> B[SIMD Mirror Flip & Bilateral Scale]
    B --> C[MediaPipe 468-pt FaceMesh]
    
    subgraph Stage 1: Ultra-Fast Geometric Pipeline
        C --> D[Bilateral EAR Calculation]
        C --> E[3D Head Pose PnP Solver]
        D --> F[3-Frame Temporal Debounce]
        E --> G[Gaze Vector & Mirror Check Zone]
    end
    
    subgraph Stage 2: Asynchronous ConvNeXt-Tiny Deep Vision Verifier
        C -.->|Decoupled Worker Queue| H[OpenCV SIMD Crop & Normalization]
        H --> I[PyTorch ConvNeXt-Tiny Inference]
        I -.->|Async Update| J[Confidence & Micro-Feature Score]
    end
    
    F --> K{Bilateral Closure >= 2.00s or PERCLOS > 35%?}
    G --> L{Off-Road Duration >= 1.80s?}
    
    K -->|YES| M[🚨 CRITICAL ACOUSTIC WARBLE ALARM]
    L -->|YES| M
    K -->|NO: <2.0s| N[Calm Indicator / Blink Tracker]
    G -->|0.4s - 1.8s| O[🟢 SAFE MIRROR CHECK ZONE]
```

### 1. Stage 1: High-Rate Geometric & Optical Iris Gaze Tracker (30+ FPS)
- **Eye Aspect Ratio (EAR)**: Computes the 3D Euclidean distance ratio across 6 canonical orbital landmarks per eye:
  $$\text{EAR} = \frac{\|p_2 - p_6\| + \|p_3 - p_5\|}{2 \|p_1 - p_4\|}$$
- **Real-Time Optical Iris Gaze Vector Tracking**: Extracts exact 3D iris coordinates relative to inner/outer canthi and eyelid boundaries. Normalized to $[-1.0, +1.0]$ on horizontal and vertical axes, detecting down-glances (phone / texting) even when head orientation stays forward.
- **3-Frame Temporal Debounce**: Filters momentary landmark micro-jitters without resetting active micro-sleep accumulators.
- **Micro-Sleep Trigger**: A continuous bilateral eye closure lasting **$\ge 2.00$ seconds** or rolling PERCLOS $> 35\%$ triggers Level-3 emergency alerts.

### 2. Stage 2: Deep Vision Backbone (ConvNeXt-Tiny & ResNet-18 Fallback)
- **ConvNeXt-Tiny Vision Backbone**: Powered by modern $7\times 7$ depthwise convolutions and inverted bottleneck blocks, achieving **98.29% subject-disjoint test accuracy** and **99.17% recall** across completely unseen test subjects.
- **Hardware Acceleration**: Natively compiled for **NVIDIA Blackwell Architecture (`sm_120`)** on the **GeForce RTX 5060 Laptop GPU** using PyTorch CUDA 12.8 with automated mixed-precision (`torch.amp.autocast('cuda', dtype=torch.float16)`) delivering $\approx 2.5\text{ms}$ inference latency.
- **Dynamic Energy Gating**: Automatically bypasses deep neural forward passes when eyes are widely open ($\text{EAR} \ge 0.30$) to preserve battery and thermals.
- **ResNet-18 Fallback**: Includes automated fallback to baseline ResNet-18 if running on legacy or CPU environments.

---

## 🚘 Intelligent Mirror-Check vs. Distraction Engine

A common flaw in driver monitoring systems is sounding false alarms when the driver glances at the rearview or side mirrors. Sentinel AI solves this using **temporal gaze classification**:

| Driver Action | Head Yaw / Pitch Angle | Duration Window | System Response |
| :--- | :--- | :--- | :--- |
| **Normal Forward Driving** | $\pm 12^\circ$ centered | Continuous | `🟢 ROAD AHEAD` — Maximum Vigilance |
| **Mirror Inspection** | Left/Right $\pm 18^\circ$ to $38^\circ$ | **$0.40\text{s} - 1.80\text{s}$** | `🟡 MIRROR CHECK` — Safe glance feedback, **0 alarms** |
| **Off-Road Distraction** | Phone, passenger, lap, away | **$\ge 1.80\text{s}$** | `🔴 DISTRACTION ALARM` — Warning tone & visual pulse |
| **Micro-Sleep Episode** | Bilateral eyelids closed ($EAR < 0.24$ or ConvNeXt Closed) | **$\ge 2.00\text{s}$** | `🚨 DANGER: FATIGUE CRITICAL` — Continuous acoustic warble |

> [!NOTE]
> **Euro NCAP / NHTSA Guidelines**: Safe off-road glances for driving mirrors range between 0.5s to 1.5s. Sentinel AI sets the distraction threshold at **1.80 seconds**, ensuring safe driving glances never trigger nuisance warnings.

---

## 🎨 Liquid Chrome Futuristic Cyber-HUD

Designed following cognitive psychology principles to minimize stress and maximize situational awareness:

```
┌────────────────────────────────────────────────────────────────────────────────────────────────┐
│  SENTINEL // DRIVER MONITOR   [ ◉ ROAD AHEAD ]    CAM: 640x480 @ 30 FPS    LATENCY: 12.4ms   │
├──────────────────────────────────────────────────────┬─────────────────────────────────────────┤
│                                                      │  VIGILANCE CORE                         │
│                  LIVE CAMERA FEED                    │      ╭──────────────╮                   │
│                                                      │     │    98.4 %     │  [ OPTIMAL ]      │
│     [  (·)  ]                 [  (·)  ]              │      ╰──────────────╯                   │
│     L-RETICLE                 R-RETICLE              ├─────────────────────────────────────────┤
│                                                      │  EMERGENCY COUNTDOWN                    │
│                                                      │      ╭──────────────╮                   │
│             + LASER SCANNER +                        │     │    1.50 s     │  [ STANDBY ]      │
│                                                      │      ╰──────────────╯                   │
│                                                      ├─────────────────────────────────────────┤
│          [ 3D ATTITUDE GYROSCOPE ]                   │  VITAL RHYTHM OSCILLOGRAPH              │
│                                                      │   /\    /\      /\    /\   [ 72 BPM ]   │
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

### Original Dataset Resources:
- **Forked Dataset**: [Download Forked Dataset](http://mrl.cs.vsb.cz/data/eyedataset/mrlEyes_2018_01.zip)
- **Original Dataset**: [Download Original MRL Eye Dataset](http://mrl.cs.vsb.cz/data/eyedataset/mrlEyes_2018_01.zip)
- **Pupil Annotations**: [Download Pupil Annotations](http://mrl.cs.vsb.cz/data/eyedataset/pupil.txt)
- **Author Reference**: [Radovan Fusek, MRL Laboratory](http://mrl.cs.vsb.cz//people/fusek/)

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
| **Precision (Close-Eyes)** | **`98.28%`** | $\frac{6,570}{6,570 + 115}$ — Only 3.48% false positive rate on open eyes (suppresses nuisance alarms). |
| **Recall (Close-Eyes)** | **`99.17%`** | $\frac{6,570}{6,570 + 55}$ — Catches 99.17% of true closed eyes, essential for active collision avoidance. |
| **CPU Latency (Batch Size = 1)** | **`25.05 ms`** | **`39.9 FPS`** throughput on standard laptop CPU across 500 timed passes (real-time capable without GPU). |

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
- **Zero False Alarms ($0\text{ events}$)**: Despite processing **6,313 real-time video frames**, the bilateral confirmation (`is_left_drowsy and is_right_drowsy`) completely eliminated nuisance alerts from single-eye glances, head tilts, and lighting shifts.
- **Natural Blink Isolation**: Natural human eye blinks registered an average duration of $0.10\text{s} - 0.21\text{s}$. The longest observed closure was **$0.21\text{s}$**, comfortably beneath the **$2.00\text{s}$** micro-sleep alarm threshold.
- **Controlled Rolling PERCLOS**: Rolling 60-second PERCLOS peaked at **$16.7\%$** during natural blink bursts, remaining well below the **$35.0\%$** sustained drowsiness threshold.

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
- **🔴 Critical Emergency Tier (Score 70–100)**: Active micro-sleep ($\text{EAR} < 0.24$ for $\ge 1.50\text{s}$) or prolonged off-road distraction ($\ge 1.80\text{s}$). Activates the high-priority dual-tone acoustic warble siren (2600 Hz ⇄ 3200 Hz) and crimson flashing hazard strobe.

---

### 2. Real-Time Geometric Landmark Modeling
- **EAR (Eye Aspect Ratio)**:
  $$\text{EAR} = \frac{\|p_2 - p_6\| + \|p_3 - p_5\|}{2 \cdot \|p_1 - p_4\|}$$
  Distinguishes natural eye blinks (100–300 ms) from micro-sleeps ($\text{EAR} < 0.24$ for $> 1.50\text{s}$).
- **MAR (Mouth Aspect Ratio)**:
  $$\text{MAR} = \frac{\|p_{13} - p_{14}\| + \|p_{82} - p_{87}\| + \|p_{312} - p_{317}\|}{2 \cdot \|p_{61} - p_{291}\|}$$
  Tracks inner lip vertical aperture against mouth width to log yawn frequency and duration ($\text{MAR} > 0.58$ for $> 1.8\text{s}$).
- **PERCLOS (% of Eye Closure)**:
  The gold-standard physiological metric measuring the percentage of time eyes are closed over a rolling 30-to-60 second window. A PERCLOS score $> 15\text{--}20\%$ indicates severe driver drowsiness.
- **Head Droop & Nodding**:
  Solves 3D head pitch via PnP. Forward drooping ($\text{pitch} > 22^\circ$ or dip below $-18^\circ$ with a slow rebound) identifies physical micro-sleep head drops.

---

### 3. Immediate-Mode HUD Pipeline vs. Traditional GUI Toolkits

In addition to the PySide6 desktop interface, Sentinel supports an **Immediate-Mode HUD Rendering Pipeline** rendered directly into each raw video frame (OpenCV BGR NumPy array) for ultra-low latency headless environments:

```
Camera Frame (NumPy BGR Array)
  │
  ├── 1. In-place Graphic Primitives
  │     ├── alpha_rect()              → Fast translucent glassmorphism via cv2.addWeighted
  │     ├── gradient_bar()            → Vectorized RGB color interpolation via np.linspace & np.stack
  │     ├── rounded_rect_border()    → Anti-aliased line segments + cv2.ellipse corner arcs
  │     └── apply_scanline_vignette() → In-place bit-shift scanline overlay (frame[::3] >> 8)
  │
  ├── 2. Dual-Engine Typography System
  │     ├── Fast Path (Latin/English): cv2.putText with Hershey fonts & 1px drop shadows
  │     └── RTL/Unicode Path (Arabic & Multilingual):
  │           • TrueType font rendering with LRU Bitmap Cache (MAX_ENTRIES = 512)
  │           • Integer alpha-blending compositing directly onto OpenCV ROI
  │
  ├── 3. Dynamic Spatial HUD Modules
  │     ├── Face Card: Adaptive floating box pinned to face bounding box with auto-repositioning
  │     ├── 3D Indicators: Trigonometric Gaze Ray projection & 3-axis Head Pose rotation triad
  │     └── Avionic Gaze Tape: Real-time mirror glance vs forward road horizontal compass
  │
  └── 4. Interactive Overlays & Events
        ├── Keyboard toggles frosted glass system configuration modal
        └── cv2.setMouseCallback tracks mouse coordinates against interactive HUD hitboxes
```

---

### 4. Deep Learning Sequence Models & Pretrained Benchmarks

| Model Architecture | Task | Strengths |
| :--- | :--- | :--- |
| **MobileNetV4 / FastViT + Bi-LSTM / GRU** | Temporal sequence classification on 16–32 consecutive frame crops | Captures dynamic patterns (gradual eyelid drooping, yawning micro-expressions) rather than single-frame snapshots. 4x–6x faster on CPU/NPU than standard ResNets. |
| **YOLOv8-Face / YOLOv11n** | Object detection for eye & mouth states | Predicts bounding boxes for `eyes_open`, `eyes_closed`, `yawning`, `normal`. Extremely fast on NVIDIA RTX GPUs via TensorRT / ONNX. |
| **Pretrained Benchmark Fine-Tuning** | Multi-condition transfer learning | Trained on multi-condition benchmark datasets: **NTHU-DDD** (National Tsing Hua University Drowsiness Dataset), **YawDD** (Yawning Detection Dataset), and **RLDD** (Real-life Drowsiness Dataset). |

---

## 🚀 Quick Start

### 1. Prerequisites
- Python 3.10, 3.11, or 3.12
- Standard RGB or Infrared USB Webcam
- Windows 10/11, macOS, or Linux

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
├── drowsiness_model.pth          # Pre-trained deep ResNet-18 baseline weights (~42.7 MB)
├── drowsiness_model_convnext.pth # High-accuracy ConvNeXt-Tiny weights (Subject-disjoint 98.29% accuracy)
├── test_rgb_webcam.py            # Live webcam tester: temporal debouncing, RGB sanity mode & 10-min benchmark
├── train_enhanced.py             # ConvNeXt-Tiny pipeline (AMP FP16, confusion matrix & latency profiling)
├── split_mrl.py                  # Subject-independent dataset partitioning utility (zero overlap)
├── split_manifest.json           # Train / Validation / Test subject assignment record
├── evaluate_metrics.py           # Metrics generator (ROC curve, PR curve, confusion matrix)
├── sentinel_engine.py            # Core engine: MediaPipe FaceMesh + bilateral ConvNeXt-Tiny + audio daemon
├── sentinel_ui.py                # Futuristic Liquid-Chrome PySide6 avionic HUD interface
├── yolo.py                       # Main application launcher
├── requirements.txt              # Pinned production dependencies
├── labels.txt                    # Class label definitions
├── README.md                     # Comprehensive system documentation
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
