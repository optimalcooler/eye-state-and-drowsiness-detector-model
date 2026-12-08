"""
SENTINEL // Autonomous Bio-Telemetry Engine
Ultra-low-latency pipeline integrating MediaPipe FaceMesh + Asynchronous ResNet-18
with debounced temporal closure modeling, head pose distraction detection
with mirror-check tolerance, and persistent audio alarm.
"""

import time
import math
import collections
from dataclasses import dataclass, field
from typing import Optional, Tuple, List
import threading
import queue

import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision.models as models
import mediapipe as mp

from PySide6.QtCore import QThread, Signal
from PySide6.QtGui import QImage

try:
    import winsound
    HAS_WINSOUND = True
except Exception:
    HAS_WINSOUND = False

try:
    import sounddevice as sd
    HAS_SOUNDDEVICE = True
except Exception:
    HAS_SOUNDDEVICE = False


# =====================================================================
# DATA CONTRACTS
# =====================================================================

@dataclass
class EyeMetric:
    state: str = "AWAKE"           # "AWAKE" | "DROWSY"
    ear: float = 0.35              # Geometric Eye Aspect Ratio
    aperture_pct: int = 100        # Openness 0-100%
    resnet_prob: float = 0.0       # Model P(sleepy) 0.0 - 1.0
    box: Tuple[int, int, int, int] = (0, 0, 0, 0)
    pupil: Tuple[int, int] = (0, 0)
    gaze_h: float = 0.0            # -1.0 (Left) to +1.0 (Right), 0.0 = forward
    gaze_v: float = 0.0            # -1.0 (Up) to +1.0 (Down), 0.0 = level
    gaze_sector: str = "FORWARD"   # "FORWARD" | "L-MIRROR" | "R-MIRROR" | "DOWN"


@dataclass
class TelemetrySnapshot:
    timestamp: float = 0.0
    fps: float = 0.0
    left_eye: EyeMetric = field(default_factory=EyeMetric)
    right_eye: EyeMetric = field(default_factory=EyeMetric)
    confidence_pct: int = 0
    fatigue_score: float = 0.0     # 0.0 - 1.0
    perclos_pct: float = 0.0       # Percentage of closure over window
    closure_duration: float = 0.0  # Seconds continuously closed
    is_closed: bool = False
    
    # Head Pose & Distraction Tracking (Euro NCAP / NHTSA aligned)
    head_pitch: float = 0.0        # Degrees (+ down, - up)
    head_yaw: float = 0.0          # Degrees (+ right, - left)
    head_roll: float = 0.0         # Degrees
    is_distracted: bool = False
    distraction_duration: float = 0.0
    distraction_state: str = "FORWARD ROAD" # "FORWARD ROAD" | "MIRROR CHECK" | "DISTRACTED" | "EYE GAZE OFF-ROAD"

    # Eyeball Optical Gaze Vector & Attention Tracking
    eye_gaze_h: float = 0.0        # -1.0 (Far Left) to +1.0 (Far Right)
    eye_gaze_v: float = 0.0        # -1.0 (Up) to +1.0 (Down / Lap / Phone)
    eye_gaze_sector: str = "FORWARD ROAD" # "FORWARD ROAD" | "MIRROR CHECK" | "OFF-ROAD GAZE"
    is_eye_distracted: bool = False
    eye_distraction_duration: float = 0.0

    # Oral Fatigue (Yawn), Head Droop & Composite Index
    mar: float = 0.0               # Mouth Aspect Ratio
    is_yawning: bool = False
    yawn_duration: float = 0.0
    yawn_count: int = 0
    head_droop_count: int = 0
    composite_fatigue_score: int = 0  # 0 - 100 Index
    fatigue_tier: str = "ALERT"    # "ALERT" (0-39) | "MODERATE" (40-69) | "CRITICAL" (70-100)

    alert_level: int = 0           # 0: Nominal, 1: Advisory, 2: Warning, 3: Critical
    alert_reason: str = "NOMINAL"  # "NOMINAL" | "MICROSLEEP" | "DISTRACTION" | "EYE_DISTRACTION" | "FATIGUE" | "COFFEE_ADVISORY"

    total_blinks: int = 0
    blinks_per_min: float = 0.0
    microsleep_events: int = 0
    distraction_events: int = 0
    latency_capture_ms: float = 0.0
    latency_inference_ms: float = 0.0
    session_elapsed_sec: float = 0.0


# =====================================================================
# PERSISTENT AUDIO ALARM DAEMON
# =====================================================================

class AudioAlarmDaemon:
    """
    Dedicated single-thread avionics audio alarm daemon.
    Eliminates thread collisions, device locking, and latency.
    """
    def __init__(self):
        self._running = True
        self.muted = False
        self.desired_level = 0
        self._test_active = False
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()

    def set_level(self, level: int):
        self.desired_level = level

    def set_muted(self, muted: bool):
        self.muted = muted

    def test_alarm(self):
        """Manual test trigger with re-entrancy protection."""
        if self._test_active:
            return
        self._test_active = True
        def _test():
            try:
                self._beep(2600, 100)
                self._beep(3200, 130)
            finally:
                self._test_active = False
        threading.Thread(target=_test, daemon=True).start()

    def stop(self):
        self._running = False
        self.desired_level = 0

    def _run_loop(self):
        while self._running:
            if self.muted or self.desired_level < 3:
                time.sleep(0.04)
                continue

            # Urgent tactical cockpit emergency alarm
            self._beep(2600, 100)
            if not self._running or self.desired_level < 3 or self.muted:
                continue
            self._beep(3200, 130)
            time.sleep(0.05)

    def _beep(self, freq: int, duration_ms: int):
        if self.muted:
            return
        if HAS_WINSOUND:
            try:
                winsound.Beep(freq, duration_ms)
                return
            except Exception:
                pass
        if HAS_SOUNDDEVICE:
            try:
                dur_s = duration_ms / 1000.0
                t = np.linspace(0, dur_s, int(44100 * dur_s), endpoint=False)
                wave = 0.45 * np.sin(2 * np.pi * freq * t)
                sd.play(wave.astype(np.float32), samplerate=44100, blocking=True)
            except Exception:
                pass


# =====================================================================
# TIME-WEIGHTED ROLLING PERCLOS TRACKER (O(1) Amortized)
# =====================================================================

class PerclosTracker:
    """
    Time-weighted rolling PERCLOS calculator over a monotonic time window.
    Prevents startup false positives via a minimum coverage gate and avoids
    frame-rate bias under variable FPS.
    """
    def __init__(self, window_sec: float = 60.0, min_coverage_sec: float = 30.0, max_dt: float = 0.25):
        self.window_sec = window_sec
        self.min_coverage_sec = min_coverage_sec
        self.max_dt = max_dt
        self._buf: collections.deque = collections.deque()  # (t_mono, dt, is_closed_float)
        self._closed_time: float = 0.0
        self._total_time: float = 0.0
        self._last_t: Optional[float] = None

    def update(self, t_mono: float, is_closed: bool) -> float:
        if self._last_t is None:
            dt = 0.0
        else:
            dt = min(max(t_mono - self._last_t, 0.0), self.max_dt)
        self._last_t = t_mono

        closed_val = 1.0 if is_closed else 0.0
        self._buf.append((t_mono, dt, closed_val))
        self._total_time += dt
        self._closed_time += dt * closed_val

        cutoff = t_mono - self.window_sec
        while self._buf and self._buf[0][0] < cutoff:
            _, old_dt, old_c = self._buf.popleft()
            self._total_time = max(0.0, self._total_time - old_dt)
            self._closed_time = max(0.0, self._closed_time - old_dt * old_c)

        return self.value

    @property
    def ready(self) -> bool:
        return self._total_time >= self.min_coverage_sec

    @property
    def value(self) -> float:
        if self._total_time <= 1e-6:
            return 0.0
        return float(np.clip((self._closed_time / self._total_time) * 100.0, 0.0, 100.0))

    def reset(self):
        self._buf.clear()
        self._closed_time = 0.0
        self._total_time = 0.0
        self._last_t = None


# =====================================================================
# SHARED IMAGE PREPROCESSING (MRL IR-DOMAIN ALIGNMENT & ASPECT RESIZE)
# =====================================================================

def preprocess_eye_crop(crop_bgr: np.ndarray, size: int = 224, clahe=None) -> np.ndarray:
    """
    Matches runtime RGB webcam crops to the MRL grayscale IR training domain:
    BGR -> Grayscale -> CLAHE contrast normalization -> resize -> 3-channel gray.
    Safe and effective for both RGB webcams and IR cameras.
    """
    if crop_bgr.ndim == 3 and crop_bgr.shape[2] == 3:
        gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    else:
        gray = crop_bgr
    if clahe is None:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
    gray = clahe.apply(gray)
    gray = cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA)
    return cv2.merge([gray, gray, gray])


def downscale_preserving_aspect(frame: np.ndarray, max_side: int = 640) -> np.ndarray:
    """Downscales a frame for MediaPipe FaceMesh without distorting 4:3 or 16:9 aspect ratios."""
    h, w = frame.shape[:2]
    long_side = max(h, w)
    if long_side <= max_side:
        return frame
    scale = max_side / float(long_side)
    new_w = max(2, int(round(w * scale)))
    new_h = max(2, int(round(h * scale)))
    return cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)


# =====================================================================
# ASYNCHRONOUS DEEP-LEARNING INFERENCE WORKER (Non-Blocking)
# =====================================================================

class AsyncNeuralWorker:
    """
    Executes deep convolutional neural network asynchronously in a dedicated worker.
    Dynamically loads ConvNeXt-Tiny if trained, with model-aware class index fallback
    to ResNet-18. Refuses to run random untrained weights and expires stale probabilities.
    """
    def __init__(self, weights_path: str = "drowsiness_model.pth", prob_ttl_sec: float = 0.18):
        import os
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.model_type = "None (EAR-Only Fallback)"
        self.weights_loaded = False
        self.closed_idx = 0  # 0 for ConvNeXt ['Close-Eyes','Open-Eyes'], 1 for ResNet ['awake','sleepy']
        self.prob_ttl_sec = prob_ttl_sec

        # Priority 1: Check for enhanced ConvNeXt-Tiny weights
        convnext_path = "drowsiness_model_convnext.pth"
        if os.path.exists(convnext_path):
            try:
                m = models.convnext_tiny(weights=None)
                in_feat = m.classifier[2].in_features
                m.classifier[2] = nn.Linear(in_feat, 2)
                state_dict = torch.load(convnext_path, map_location=self.device)
                m.load_state_dict(state_dict)
                self.model = m
                self.closed_idx = 0  # ['Close-Eyes', 'Open-Eyes']
                self.model_type = "ConvNeXt-Tiny (Vision Transformer Backbone)"
                self.weights_loaded = True
                print(f"[Sentinel] Loaded modern {self.model_type} from {convnext_path} (closed_idx={self.closed_idx})")
            except Exception as e:
                print(f"[Sentinel] Warning: Could not load ConvNeXt ({e}), trying ResNet-18 fallback.")

        # Priority 2: ResNet-18 fallback (legacy class order: 0=awake, 1=sleepy)
        if not self.weights_loaded and os.path.exists(weights_path):
            try:
                m = models.resnet18(weights=None)
                m.fc = nn.Linear(m.fc.in_features, 2)
                state_dict = torch.load(weights_path, map_location=self.device)
                m.load_state_dict(state_dict)
                self.model = m
                self.closed_idx = 1  # ['awake', 'sleepy']
                self.weights_loaded = True
                self.model_type = "ResNet-18"
                print(f"[Sentinel] Loaded ResNet-18 fallback from {weights_path} (closed_idx={self.closed_idx})")
            except Exception as e:
                print(f"[Sentinel] Warning: Could not load ResNet weights from {weights_path} ({e})")

        if self.weights_loaded and self.model is not None:
            self.model.to(self.device)
            self.model.eval()
            if self.device.type == "cpu":
                torch.set_num_threads(6)
            else:
                print(f"[Sentinel] Accelerated on GPU: {torch.cuda.get_device_name(0)} (FP16 Tensor Cores Active)")
        else:
            print("[Sentinel] WARNING: No trained weights loaded — refusing to run random model (EAR-only mode).")

        self._queue = queue.Queue(maxsize=1)
        self._lock = threading.Lock()
        self._clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
        self._norm_mean = torch.tensor([0.485, 0.456, 0.406], device=self.device, dtype=torch.float32).view(1, 3, 1, 1)
        self._norm_std = torch.tensor([0.229, 0.224, 0.225], device=self.device, dtype=torch.float32).view(1, 3, 1, 1)
        self._latest_result: Tuple[float, float, float] = (0.0, 0.0, 0.0)  # (p_l, p_r, t_mono)
        self._error_count = 0
        self._running = self.weights_loaded
        self._thread: Optional[threading.Thread] = None
        if self._running:
            self._thread = threading.Thread(target=self._inference_loop, daemon=True)
            self._thread.start()

    def submit_crops(self, crop_l: np.ndarray, crop_r: np.ndarray):
        if not self.weights_loaded or self.model is None:
            return
        if crop_l is None or crop_r is None or crop_l.size == 0 or crop_r.size == 0:
            return
        if self._queue.empty():
            try:
                self._queue.put_nowait((crop_l.copy(), crop_r.copy()))
            except queue.Full:
                pass

    def get_latest_probs(self) -> Optional[Tuple[float, float]]:
        """Returns (p_l_closed, p_r_closed) if fresh within TTL, else None."""
        if not self.weights_loaded:
            return None
        with self._lock:
            p_l, p_r, t_ts = self._latest_result
        if t_ts <= 0.0 or (time.monotonic() - t_ts) > self.prob_ttl_sec:
            return None
        return (p_l, p_r)

    def reset(self):
        """Expires cached probabilities and flushes pending crops (e.g., on face loss)."""
        with self._lock:
            self._latest_result = (0.0, 0.0, 0.0)
        try:
            while True:
                self._queue.get_nowait()
        except queue.Empty:
            pass

    def stop(self):
        if not self._running:
            return
        self._running = False
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)

    def _inference_loop(self):
        is_cuda = (self.device.type == "cuda")
        while self._running:
            try:
                cl_res, cr_res = self._queue.get(timeout=0.04)
            except queue.Empty:
                continue

            try:
                cl_proc = preprocess_eye_crop(cl_res, size=224, clahe=self._clahe)
                cr_proc = preprocess_eye_crop(cr_res, size=224, clahe=self._clahe)
                b_np = np.stack([cl_proc, cr_proc])

                b_tensor = torch.from_numpy(b_np).permute(0, 3, 1, 2).to(
                    self.device, dtype=torch.float32, non_blocking=is_cuda
                )
                b_tensor.div_(255.0).sub_(self._norm_mean).div_(self._norm_std)

                with torch.inference_mode():
                    if is_cuda:
                        with torch.amp.autocast('cuda', dtype=torch.float16):
                            logits = self.model(b_tensor)
                    else:
                        logits = self.model(b_tensor)
                    probs = torch.softmax(logits, dim=1)

                p_l = float(probs[0, self.closed_idx].item())
                p_r = float(probs[1, self.closed_idx].item())
                with self._lock:
                    self._latest_result = (p_l, p_r, time.monotonic())
            except Exception as e:
                self._error_count += 1
                if self._error_count <= 5 or self._error_count % 50 == 0:
                    print(f"[Sentinel] CNN inference error (#{self._error_count}): {e!r}", flush=True)


# =====================================================================
# INFERENCE WORKER THREAD (Ultra-Low-Latency Producer)
# =====================================================================

class SentinelPipelineWorker(QThread):
    """
    Independent QThread capturing video frames and executing hybrid
    MediaPipe 3D Mesh + Asynchronous ResNet-18 inference, transmitting
    QImage and telemetry packets via zero-backpressure Qt Signals.
    """
    frame_ready = Signal(QImage, TelemetrySnapshot)
    error_signal = Signal(str)

    # Canonical MediaPipe FaceMesh eye landmarks by IMAGE side:
    # Image Left (x < 0.5)  = User's physical LEFT eye when frame is mirrored (cv2.flip(frame, 1))
    # Image Right (x > 0.5) = User's physical RIGHT eye when frame is mirrored (cv2.flip(frame, 1))
    IMAGE_LEFT_EYE_INDICES  = [33, 160, 158, 133, 153, 144]   # p1, p2, p3, p4, p5, p6
    IMAGE_RIGHT_EYE_INDICES = [362, 385, 387, 263, 373, 380]  # p1, p2, p3, p4, p5, p6
    IMAGE_LEFT_IRIS_INDEX   = 468
    IMAGE_RIGHT_IRIS_INDEX  = 473

    # Backward-compatible aliases (match mirrored webcam screen coordinates)
    SCREEN_LEFT_EYE_INDICES  = IMAGE_LEFT_EYE_INDICES
    SCREEN_RIGHT_EYE_INDICES = IMAGE_RIGHT_EYE_INDICES
    SCREEN_LEFT_IRIS_INDEX   = IMAGE_LEFT_IRIS_INDEX
    SCREEN_RIGHT_IRIS_INDEX  = IMAGE_RIGHT_IRIS_INDEX

    def __init__(self, camera_index: int = 0, weights_path: str = "drowsiness_model.pth", mirror_frame: bool = True):
        super().__init__()
        self.camera_index = camera_index
        self.weights_path = weights_path
        self.mirror_frame = mirror_frame
        self._running = False
        self.gui_busy = False
        self.mutex = threading.Lock()

        # Bind anatomical left/right eye indices explicitly based on horizontal flip state
        if self.mirror_frame:
            self.left_eye_indices = self.IMAGE_LEFT_EYE_INDICES
            self.right_eye_indices = self.IMAGE_RIGHT_EYE_INDICES
            self.left_iris_index = self.IMAGE_LEFT_IRIS_INDEX
            self.right_iris_index = self.IMAGE_RIGHT_IRIS_INDEX
        else:
            self.left_eye_indices = self.IMAGE_RIGHT_EYE_INDICES
            self.right_eye_indices = self.IMAGE_LEFT_EYE_INDICES
            self.left_iris_index = self.IMAGE_RIGHT_IRIS_INDEX
            self.right_iris_index = self.IMAGE_LEFT_IRIS_INDEX

        # Calibration & Thresholds
        self.ear_threshold = 0.24         # Robust closure threshold for webcams
        self.resnet_threshold = 0.60      # CNN sleepy confidence threshold
        self.max_normal_blink_sec = 0.45  # Natural blink upper bound (50ms - 450ms)
        self.warning_closure_sec = 0.55   # Sluggish closure visual advisory threshold
        self.critical_closure_sec = 2.00  # Micro-sleep emergency alarm threshold
        self.closure_grace_sec = 0.08     # Time-based jitter bridge (only for closures >= 0.35s)
        self.perclos_window_sec = 60.0

        # Head Pose Distraction vs Mirror Glance Thresholds
        # Healthy mirror checks take 0.5s - 1.5s; distraction alarms at 1.80s
        self.distraction_threshold_sec = 1.80
        self.head_away_start_time: Optional[float] = None
        self.distraction_event_count: int = 0
        self._phone_glance_hold_until: float = 0.0

        # Temporal Tracking with Time-Based Grace (Monotonic Clock)
        self.closure_start_time: Optional[float] = None
        self.last_closed_ts: Optional[float] = None
        self.consecutive_open_frames = 0
        self.total_blinks: int = 0
        self.last_blink_duration_ms: float = 0.0
        self.blink_timestamps = collections.deque(maxlen=100)
        self.microsleep_count: int = 0
        self.perclos_tracker = PerclosTracker(window_sec=self.perclos_window_sec, min_coverage_sec=30.0)
        self.last_perclos_pct: float = 0.0
        self._perclos_alarm_latched: bool = False
        self._last_perclos_alarm_time: float = -999.0
        self._audio_hold_until: float = 0.0
        self.session_start_mono = time.monotonic()

        # Face-Loss Grace & Escalation Tracking
        self.FACE_LOSS_GRACE_SEC = 0.50
        self.FACE_LOSS_ALARM_SEC = 2.00
        self.face_lost_since: Optional[float] = None
        self._drowsy_before_face_loss: bool = False

        # Oral Fatigue (Yawn) & Head Droop Modeling
        self.mar_threshold = 0.58
        self.yawn_duration_sec = 1.80
        self.yawn_start_time: Optional[float] = None
        self.yawn_count = 0
        self.head_nod_start_time: Optional[float] = None
        self._head_nod_counted: bool = False
        self.head_droop_count = 0

        # Optical Iris Gaze Tracking & Reference Calibration
        self.calib_gaze_h = 0.0
        self.calib_gaze_v = 0.0
        self._pending_gaze_calib = False
        self._gaze_smoother_h = 0.0
        self._gaze_smoother_v = 0.0
        self._last_frame_mono: Optional[float] = None

        # Per-User Auto-EAR Calibration & Per-Eye Hysteresis
        self._open_ear_baseline: float = 0.34
        self._ear_calib_samples: Optional[List[float]] = []
        self._ear_calib_start_mono: Optional[float] = None
        self._ear_calib_duration_sec: float = 12.0
        self._user_ear_override: bool = False
        self._left_eye_drowsy_state: bool = False
        self._right_eye_drowsy_state: bool = False

        # Initialize Asynchronous Neural Engine & Audio Daemon
        self.neural_engine = AsyncNeuralWorker(self.weights_path)
        self.device = self.neural_engine.device
        self.weights_loaded = self.neural_engine.weights_loaded
        self.audio = AudioAlarmDaemon()

    def update_sensitivity(self, ear_thresh: float, resnet_thresh: float, warning_sec: float, critical_sec: float, distraction_sec: float = 1.80):
        with self.mutex:
            self.ear_threshold = ear_thresh
            self._user_ear_override = True
            self._ear_calib_samples = None
            self.resnet_threshold = resnet_thresh
            self.warning_closure_sec = warning_sec
            self.critical_closure_sec = critical_sec
            self.distraction_threshold_sec = distraction_sec

    def calibrate_gaze(self):
        """Signals worker to recalibrate center resting gaze and restart EAR baseline calibration."""
        with self.mutex:
            self._pending_gaze_calib = True
            self._user_ear_override = False
            self._ear_calib_samples = []
            self._ear_calib_start_mono = None

    def set_muted(self, muted: bool):
        self.audio.set_muted(muted)

    def test_audio(self):
        self.audio.test_alarm()

    def _open_camera(self) -> cv2.VideoCapture:
        import os
        cap = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(self.camera_index)
        if not cap.isOpened():
            cap = cv2.VideoCapture(self.camera_index)
        if cap.isOpened():
            try:
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            except Exception:
                pass
            try:
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            except Exception:
                pass
            cap.set(cv2.CAP_PROP_FPS, 30)
        return cap

    def run(self):
        cap = self._open_camera()
        if not cap.isOpened():
            self.error_signal.emit(f"Failed to initialize Camera index {self.camera_index}")
            return

        # Initialize MediaPipe FaceMesh
        mp_face_mesh = mp.solutions.face_mesh
        face_mesh = mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.55,
            min_tracking_confidence=0.55
        )

        self._running = True
        self.session_start_mono = time.monotonic()
        prev_frame_mono = self.session_start_mono
        fps_smoother = 30.0
        consecutive_read_failures = 0

        while self._running:
            t_cap_start = time.perf_counter()
            ret, frame = cap.read()
            now_mono = time.monotonic()
            t_cap_end = time.perf_counter()

            if not ret or frame is None or frame.size == 0:
                consecutive_read_failures += 1
                if consecutive_read_failures == 30:
                    self.error_signal.emit("Camera stream lost — attempting reconnect...")
                    cap.release()
                    time.sleep(0.5)
                    if not self._running:
                        break
                    cap = self._open_camera()
                    consecutive_read_failures = 0
                else:
                    time.sleep(0.01)
                continue
            consecutive_read_failures = 0

            if self.mirror_frame:
                frame = cv2.flip(frame, 1)
            h, w, c = frame.shape

            # Fast MediaPipe tracking on aspect-ratio-preserving proxy downscale
            t_inf_start = time.perf_counter()
            small_frame = downscale_preserving_aspect(frame, max_side=640)
            rgb_small = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)
            results = face_mesh.process(rgb_small)

            dt = max(now_mono - prev_frame_mono, 1e-4)
            prev_frame_mono = now_mono
            alpha_fps = 1.0 - math.exp(-dt / 0.35)
            fps_smoother = (1.0 - alpha_fps) * fps_smoother + alpha_fps * (1.0 / dt)

            telemetry = TelemetrySnapshot(
                timestamp=time.time(),
                fps=round(fps_smoother, 1),
                session_elapsed_sec=now_mono - self.session_start_mono,
                latency_capture_ms=(t_cap_end - t_cap_start) * 1000.0
            )

            if results.multi_face_landmarks:
                self.face_lost_since = None
                self._drowsy_before_face_loss = False
                landmarks = results.multi_face_landmarks[0].landmark
                self._analyze_facial_telemetry(frame, landmarks, w, h, telemetry, now_mono, dt)
            else:
                self._handle_no_face_detected(telemetry, now_mono)

            t_inf_end = time.perf_counter()
            telemetry.latency_inference_ms = (t_inf_end - t_inf_start) * 1000.0

            if not self.gui_busy:
                self.gui_busy = True
                bytes_per_line = c * w
                q_img = QImage(frame.data, w, h, bytes_per_line, QImage.Format_BGR888).copy()
                self.frame_ready.emit(q_img, telemetry)

        face_mesh.close()
        cap.release()
        self.neural_engine.stop()
        self.audio.stop()

    def stop(self):
        self._running = False
        self.audio.stop()
        if not self.wait(2500):
            print("[Sentinel] Warning: Capture thread did not exit within 2.5s timeout.", flush=True)
        self.neural_engine.stop()

    # -----------------------------------------------------------------
    # PIPELINE MATHEMATICS & GEOMETRY
    # -----------------------------------------------------------------

    @staticmethod
    def _calculate_ear(landmarks, indices, w: int, h: int) -> float:
        p0 = landmarks[indices[0]]
        p1 = landmarks[indices[1]]
        p2 = landmarks[indices[2]]
        p3 = landmarks[indices[3]]
        p4 = landmarks[indices[4]]
        p5 = landmarks[indices[5]]
        d_v1 = math.hypot((p1.x - p5.x) * w, (p1.y - p5.y) * h)
        d_v2 = math.hypot((p2.x - p4.x) * w, (p2.y - p4.y) * h)
        d_h = math.hypot((p0.x - p3.x) * w, (p0.y - p3.y) * h) + 1e-6
        return (d_v1 + d_v2) / (2.0 * d_h)

    @staticmethod
    def _calculate_mar(landmarks, w: int, h: int) -> float:
        """
        Calculates Mouth Aspect Ratio (MAR) for real-time oral yawn detection.
        Uses 3 vertical inner-lip pairs and horizontal mouth corner distance (zero NumPy allocs).
        """
        p13, p14 = landmarks[13], landmarks[14]
        p82, p87 = landmarks[82], landmarks[87]
        p312, p317 = landmarks[312], landmarks[317]
        p61, p291 = landmarks[61], landmarks[291]

        d_v1 = math.hypot((p13.x - p14.x) * w, (p13.y - p14.y) * h)
        d_v2 = math.hypot((p82.x - p87.x) * w, (p82.y - p87.y) * h)
        d_v3 = math.hypot((p312.x - p317.x) * w, (p312.y - p317.y) * h)
        d_h = math.hypot((p61.x - p291.x) * w, (p61.y - p291.y) * h) + 1e-6
        return (d_v1 + d_v2 + d_v3) / (2.0 * d_h)

    def _extract_eye_crop(self, frame, landmarks, indices, w: int, h: int, pad_scale: float = 0.22):
        xs = [int(landmarks[idx].x * w) for idx in indices]
        ys = [int(landmarks[idx].y * h) for idx in indices]
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)

        box_w = max_x - min_x
        box_h = max_y - min_y
        side = max(box_w, box_h)
        cx = (min_x + max_x) // 2
        cy = (min_y + max_y) // 2
        half = int(side * (0.5 + pad_scale))

        x1 = max(0, cx - half)
        y1 = max(0, cy - half)
        x2 = min(w, cx + half)
        y2 = min(h, cy + half)

        crop = frame[y1:y2, x1:x2]
        return crop, (x1, y1, x2, y2)

    @staticmethod
    def _estimate_head_pose(landmarks, w: int, h: int, mirrored: bool = True) -> Tuple[float, float, float]:
        """
        2D geometric head pose estimator (pitch, yaw, roll in approximate degrees).
        Explicitly accounts for horizontal frame mirroring (`cv2.flip(frame, 1)`):
        - Positive Yaw: Driver looking toward their physical RIGHT mirror.
        - Negative Yaw: Driver looking toward their physical LEFT mirror.
        - Positive Pitch: Driver tilting chin DOWN (phone / lap / head droop).
        """
        nose_x, nose_y = landmarks[1].x * w, landmarks[1].y * h
        chin_x, chin_y = landmarks[152].x * w, landmarks[152].y * h
        # Landmark 33 is always on Image Left (x < 0.5); Landmark 263 is on Image Right (x > 0.5)
        img_l_x, img_l_y = landmarks[33].x * w, landmarks[33].y * h
        img_r_x, img_r_y = landmarks[263].x * w, landmarks[263].y * h

        d_img_l = math.hypot(nose_x - img_l_x, nose_y - img_l_y)
        d_img_r = math.hypot(nose_x - img_r_x, nose_y - img_r_y)
        # On a mirrored frame, turning physically RIGHT moves nose toward Image Right (d_img_l > d_img_r)
        yaw_sign = 1.0 if mirrored else -1.0
        yaw_raw = yaw_sign * ((d_img_l - d_img_r) / (d_img_l + d_img_r + 1e-5)) * 90.0
        yaw = max(-90.0, min(90.0, yaw_raw))

        eye_cx = 0.5 * (img_l_x + img_r_x)
        eye_cy = 0.5 * (img_l_y + img_r_y)
        face_height = math.hypot(chin_x - eye_cx, chin_y - eye_cy) + 1e-5
        nose_relative = (nose_y - eye_cy) / face_height
        pitch = max(-90.0, min(90.0, (nose_relative - 0.35) * 120.0))

        roll_sign = 1.0 if mirrored else -1.0
        roll = roll_sign * math.degrees(math.atan2(img_r_y - img_l_y, img_r_x - img_l_x))

        return (
            0.0 if math.isnan(pitch) else pitch,
            0.0 if math.isnan(yaw) else yaw,
            0.0 if math.isnan(roll) else roll
        )

    @staticmethod
    def _calculate_eye_gaze_offsets(landmarks, w: int, h: int, mirrored: bool = True) -> Tuple[float, float, float, float]:
        """
        Calculates horizontal and vertical iris position relative to eye corners and eyelids.
        Accounts for `mirrored` (cv2.flip(frame, 1)):
        Returns: (left_eye_gh, left_eye_gv, right_eye_gh, right_eye_gv) in [-1.0, 1.0].
        - Positive H: Looking toward driver's physical RIGHT mirror.
        - Negative H: Looking toward driver's physical LEFT mirror.
        - Positive V: Looking DOWN (Phone / Dashboard). Negative V: Looking UP.
        """
        def _get_offsets(outer_idx: int, inner_idx: int, top_idx: int, bot_idx: int, iris_idx: int):
            p_out_x, p_out_y = landmarks[outer_idx].x * w, landmarks[outer_idx].y * h
            p_inn_x, p_inn_y = landmarks[inner_idx].x * w, landmarks[inner_idx].y * h
            p_top_x, p_top_y = landmarks[top_idx].x * w, landmarks[top_idx].y * h
            p_bot_x, p_bot_y = landmarks[bot_idx].x * w, landmarks[bot_idx].y * h
            p_ir_x, p_ir_y = landmarks[iris_idx].x * w, landmarks[iris_idx].y * h

            eye_w = math.hypot(p_inn_x - p_out_x, p_inn_y - p_out_y) + 1e-6
            center_x = 0.5 * (p_out_x + p_inn_x)
            norm_h = max(-1.0, min(1.0, (p_ir_x - center_x) / (eye_w * 0.45)))

            eye_h = math.hypot(p_bot_x - p_top_x, p_bot_y - p_top_y) + 1e-6
            center_y = 0.5 * (p_top_y + p_bot_y)
            norm_v = max(-1.0, min(1.0, (p_ir_y - center_y) / (eye_h * 0.45)))

            return norm_h, norm_v

        # Image Left eye (x < 0.5): landmarks 33, 133, 159, 145, iris 468
        img_l_gh, img_l_gv = _get_offsets(33, 133, 159, 145, 468)
        # Image Right eye (x > 0.5): landmarks 263, 362, 386, 374, iris 473
        img_r_gh, img_r_gv = _get_offsets(263, 362, 386, 374, 473)

        if mirrored:
            # On horizontally flipped frame: Image Left == User's Left Eye, Image Right == User's Right Eye
            return img_l_gh, img_l_gv, img_r_gh, img_r_gv
        else:
            # On unflipped camera frame: Image Right == User's Left Eye, Image Left == User's Right Eye, H inverted
            return -img_r_gh, img_r_gv, -img_l_gh, img_l_gv

    @staticmethod
    def _fuse_eye_drowsy(
        ear: float,
        prob_sleep: float,
        has_fresh_cnn: bool,
        open_baseline: float,
        ear_thresh: float,
        is_looking_down: bool,
        prev_drowsy: bool,
    ) -> bool:
        """
        Weighted geometric-EAR + CNN fusion with fast-reopen override, per-eye hysteresis,
        and strong downward-glance / phone-viewing guard.
        - Fast-reopen override eliminates phantom +150-250ms blink tails caused by async CNN lag.
        - Phone-glance guard prevents half-lidded downward glances from registering as microsleeps.
        """
        ear_span = max(open_baseline - (ear_thresh * 0.65), 0.05)
        ear_close_score = max(0.0, min(1.0, (open_baseline - ear) / ear_span))

        # Fast-reopen geometric override: when eyelid clearly snaps open, don't let a stale
        # closed CNN probability from 100ms ago keep hysteresis latched closed!
        if ear >= (ear_thresh * 1.12) and ear_close_score < 0.22:
            return False

        if has_fresh_cnn:
            if is_looking_down:
                # Looking down at phone naturally lowers EAR; require strong CNN closed confirmation
                if prob_sleep < 0.72:
                    return False
                score = 0.20 * ear_close_score + 0.80 * prob_sleep
                return (score >= 0.55) if prev_drowsy else (score >= 0.68)
            score = 0.50 * ear_close_score + 0.50 * prob_sleep
        else:
            if is_looking_down:
                # Without fresh CNN during a downward glance, only flag extreme physical eyelid closure
                return ear < (ear_thresh * 0.65)
            score = ear_close_score

        return (score >= 0.42) if prev_drowsy else (score >= 0.60)

    def _analyze_facial_telemetry(
        self,
        frame,
        landmarks,
        w: int,
        h: int,
        telemetry: TelemetrySnapshot,
        now: float,
        dt: float,
    ):
        with self.mutex:
            ear_threshold = self.ear_threshold
            open_ear_baseline = self._open_ear_baseline
            warning_closure_sec = self.warning_closure_sec
            critical_closure_sec = self.critical_closure_sec
            distraction_threshold_sec = self.distraction_threshold_sec

        # 1. Geometric EAR & Head Pose (anatomically aligned for mirror_frame flip state)
        ear_l = self._calculate_ear(landmarks, self.left_eye_indices, w, h)
        ear_r = self._calculate_ear(landmarks, self.right_eye_indices, w, h)
        avg_ear = 0.5 * (ear_l + ear_r)

        pitch, yaw, roll = self._estimate_head_pose(landmarks, w, h, mirrored=self.mirror_frame)
        telemetry.head_pitch = round(pitch, 1)
        telemetry.head_yaw = round(yaw, 1)
        telemetry.head_roll = round(roll, 1)

        # 1b. Per-User EAR Auto-Calibration (first 12s of forward open-eye tracking)
        if self._ear_calib_samples is not None and not self._user_ear_override:
            if self._ear_calib_start_mono is None:
                self._ear_calib_start_mono = now
            if avg_ear > 0.14 and abs(yaw) < 18.0 and pitch < 13.0:
                self._ear_calib_samples.append(avg_ear)
            if (now - self._ear_calib_start_mono) >= self._ear_calib_duration_sec:
                if len(self._ear_calib_samples) >= 40:
                    open_ear = float(np.percentile(self._ear_calib_samples, 70))
                    new_thresh = float(np.clip(0.65 * open_ear, 0.15, 0.28))
                    with self.mutex:
                        self._open_ear_baseline = max(open_ear, new_thresh + 0.06)
                        self.ear_threshold = new_thresh
                        ear_threshold = new_thresh
                        open_ear_baseline = self._open_ear_baseline
                    print(
                        f"[Sentinel] Per-User EAR Auto-Calibrated: "
                        f"open_baseline={open_ear:.3f}, threshold={new_thresh:.3f}",
                        flush=True,
                    )
                self._ear_calib_samples = None

        # 2. Pupil/Iris locations (mirror-aware)
        num_landmarks = len(landmarks)
        if num_landmarks > self.left_iris_index:
            l_iris = (int(landmarks[self.left_iris_index].x * w), int(landmarks[self.left_iris_index].y * h))
        else:
            p1, p4 = self.left_eye_indices[0], self.left_eye_indices[3]
            l_iris = (int((landmarks[p1].x + landmarks[p4].x) * 0.5 * w), int((landmarks[p1].y + landmarks[p4].y) * 0.5 * h))

        if num_landmarks > self.right_iris_index:
            r_iris = (int(landmarks[self.right_iris_index].x * w), int(landmarks[self.right_iris_index].y * h))
        else:
            p1, p4 = self.right_eye_indices[0], self.right_eye_indices[3]
            r_iris = (int((landmarks[p1].x + landmarks[p4].x) * 0.5 * w), int((landmarks[p1].y + landmarks[p4].y) * 0.5 * h))

        # 3. Optical Iris Gaze Tracking & Phone-Downward Detection
        l_gh, l_gv, r_gh, r_gv = self._calculate_eye_gaze_offsets(landmarks, w, h, mirrored=self.mirror_frame)
        raw_gaze_h = 0.5 * (l_gh + r_gh)
        raw_gaze_v = 0.5 * (l_gv + r_gv)

        # Keep gaze active on half-lidded downward phone glances (floor = max(0.11, 0.55 * thresh))
        # while suppressing gaze when eyes are genuinely shut
        gaze_ear_floor = max(0.11, 0.55 * ear_threshold)
        eyes_open_for_gaze = min(ear_l, ear_r) > gaze_ear_floor

        if self._pending_gaze_calib and min(ear_l, ear_r) > (0.85 * ear_threshold):
            with self.mutex:
                self.calib_gaze_h = raw_gaze_h
                self.calib_gaze_v = raw_gaze_v
                self._pending_gaze_calib = False
                print(f"[Sentinel] Road Gaze Baseline Calibrated: H={self.calib_gaze_h:.2f}, V={self.calib_gaze_v:.2f}")

        if eyes_open_for_gaze:
            gaze_h = raw_gaze_h - self.calib_gaze_h
            gaze_v = raw_gaze_v - self.calib_gaze_v
            # Time-constant EMA (FPS-invariant, tau = 100ms)
            alpha_gaze = 1.0 - math.exp(-min(dt, 0.25) / 0.10)
            self._gaze_smoother_h = (1.0 - alpha_gaze) * self._gaze_smoother_h + alpha_gaze * gaze_h
            self._gaze_smoother_v = (1.0 - alpha_gaze) * self._gaze_smoother_v + alpha_gaze * gaze_v

        smooth_gh = max(-1.0, min(1.0, self._gaze_smoother_h))
        smooth_gv = max(-1.0, min(1.0, self._gaze_smoother_v))

        telemetry.eye_gaze_h = round(smooth_gh, 2)
        telemetry.eye_gaze_v = round(smooth_gv, 2)

        # Phone / downward-lap glance detection (handles head-down + eyes-down AND eyes-only down)
        is_phone_glance = (
            (pitch > 13.0 and smooth_gv > 0.28)
            or (pitch > 19.0)
            or (eyes_open_for_gaze and smooth_gv > 0.38)
        )
        if is_phone_glance:
            self._phone_glance_hold_until = now + 0.60
        is_downward_glance = is_phone_glance or (now < self._phone_glance_hold_until and pitch > 11.0)

        # 4. Eye crops for Asynchronous Deep Learning with Fast-Reopen & Phone Confirmation
        crop_l, box_l = self._extract_eye_crop(frame, landmarks, self.left_eye_indices, w, h)
        crop_r, box_r = self._extract_eye_crop(frame, landmarks, self.right_eye_indices, w, h)

        need_cnn_verify = (
            ear_l < 0.30 or ear_r < 0.30
            or self._left_eye_drowsy_state or self._right_eye_drowsy_state
            or self.closure_start_time is not None
            or is_downward_glance
            or (getattr(self, '_loop_counter', 0) % 4 == 0)
        )
        if need_cnn_verify:
            self.neural_engine.submit_crops(crop_l, crop_r)
        self._loop_counter = getattr(self, '_loop_counter', 0) + 1

        latest_probs = self.neural_engine.get_latest_probs()
        if latest_probs is not None:
            prob_l_sleep, prob_r_sleep = latest_probs
            has_fresh_cnn = True
        else:
            prob_l_sleep, prob_r_sleep = 0.0, 0.0
            has_fresh_cnn = False

        aperture_l = int(np.clip((ear_l / max(open_ear_baseline, 0.20)) * 100, 0, 100))
        aperture_r = int(np.clip((ear_r / max(open_ear_baseline, 0.20)) * 100, 0, 100))

        is_left_drowsy = self._fuse_eye_drowsy(
            ear_l, prob_l_sleep, has_fresh_cnn, open_ear_baseline, ear_threshold,
            is_downward_glance, self._left_eye_drowsy_state,
        )
        is_right_drowsy = self._fuse_eye_drowsy(
            ear_r, prob_r_sleep, has_fresh_cnn, open_ear_baseline, ear_threshold,
            is_downward_glance, self._right_eye_drowsy_state,
        )
        self._left_eye_drowsy_state = is_left_drowsy
        self._right_eye_drowsy_state = is_right_drowsy

        # Bilateral confirmation (AND logic) computed early so sector/distraction labels stay consistent
        frame_eyes_closed = is_left_drowsy and is_right_drowsy

        if frame_eyes_closed:
            telemetry.eye_gaze_sector = "EYES CLOSED"
        elif is_phone_glance or (eyes_open_for_gaze and smooth_gv > 0.38):
            telemetry.eye_gaze_sector = "LOOKING DOWN (PHONE)"
        elif smooth_gh < -0.32:
            telemetry.eye_gaze_sector = "L-MIRROR"
        elif smooth_gh > 0.32:
            telemetry.eye_gaze_sector = "R-MIRROR"
        else:
            telemetry.eye_gaze_sector = "FORWARD ROAD"

        telemetry.left_eye = EyeMetric(
            state="DROWSY" if is_left_drowsy else "AWAKE",
            ear=round(ear_l, 3),
            aperture_pct=aperture_l,
            resnet_prob=round(prob_l_sleep, 2),
            box=box_l,
            pupil=l_iris,
            gaze_h=round(l_gh, 2),
            gaze_v=round(l_gv, 2),
            gaze_sector=telemetry.eye_gaze_sector
        )
        telemetry.right_eye = EyeMetric(
            state="DROWSY" if is_right_drowsy else "AWAKE",
            ear=round(ear_r, 3),
            aperture_pct=aperture_r,
            resnet_prob=round(prob_r_sleep, 2),
            box=box_r,
            pupil=r_iris,
            gaze_h=round(r_gh, 2),
            gaze_v=round(r_gv, 2),
            gaze_sector=telemetry.eye_gaze_sector
        )
        telemetry.confidence_pct = int(np.clip((prob_l_sleep + prob_r_sleep) * 50.0, 0, 100))

        # 5. FUSED ATTENTION & DISTRACTION VS. MIRROR CHECK VS. PHONE GLANCE
        # Head turned away or tilted down/up
        is_head_away = (abs(yaw) > 28.0) or (pitch > 19.0) or (pitch < -26.0)

        # Eyeballs looking away (horizontal mirror/side glance OR downward phone glance)
        # Suppressed when eyes are genuinely bilaterally closed so microsleeps never misclassify as distraction
        is_eyes_away = (not frame_eyes_closed) and (
            is_phone_glance or (eyes_open_for_gaze and ((abs(smooth_gh) > 0.38) or (smooth_gv > 0.38)))
        )
        is_looking_down = (not frame_eyes_closed) and is_phone_glance
        is_looking_away = (not frame_eyes_closed) and (is_head_away or is_eyes_away)

        if is_looking_away:
            if self.head_away_start_time is None:
                self.head_away_start_time = now
            dist_dur = now - self.head_away_start_time
            telemetry.distraction_duration = round(dist_dur, 2)

            if dist_dur >= distraction_threshold_sec:
                if is_eyes_away and not is_head_away:
                    telemetry.distraction_state = "EYE GAZE OFF-ROAD"
                    telemetry.is_eye_distracted = True
                elif is_looking_down:
                    telemetry.distraction_state = "LOOKING DOWN (PHONE)"
                    telemetry.is_eye_distracted = True
                else:
                    telemetry.distraction_state = "DISTRACTED"
                    telemetry.is_eye_distracted = False
                telemetry.is_distracted = True
            elif dist_dur >= 0.40:
                # Only horizontal checks are safe MIRROR CHECK; downward glances are phone/lap
                telemetry.distraction_state = "LOOKING DOWN (PHONE)" if is_looking_down else "MIRROR CHECK"
                telemetry.is_distracted = False
                telemetry.is_eye_distracted = False
            else:
                telemetry.distraction_state = "FORWARD ROAD"
                telemetry.is_distracted = False
                telemetry.is_eye_distracted = False
        else:
            if self.head_away_start_time is not None:
                past_dur = now - self.head_away_start_time
                if past_dur >= distraction_threshold_sec:
                    self.distraction_event_count += 1
                self.head_away_start_time = None
            telemetry.distraction_duration = 0.0
            telemetry.distraction_state = "FORWARD ROAD"
            telemetry.is_distracted = False
            telemetry.is_eye_distracted = False

        telemetry.distraction_events = self.distraction_event_count

        # 6. CRISP BILATERAL CLOSURE & BLINK EVALUATION (Zero Blink-Tail Inflation)
        if frame_eyes_closed:
            self.consecutive_open_frames = 0
            if self.closure_start_time is None:
                self.closure_start_time = now
            self.last_closed_ts = now
            closure_dur = now - self.closure_start_time
            telemetry.closure_duration = round(closure_dur, 2)
            telemetry.is_closed = True
            self.perclos_tracker.update(now, True)
        else:
            self.consecutive_open_frames += 1
            # Always log actual open state to PERCLOS
            self.perclos_tracker.update(now, False)
            if self.closure_start_time is not None:
                end_ts = self.last_closed_ts if self.last_closed_ts is not None else self.closure_start_time
                closed_so_far = max(0.0, end_ts - self.closure_start_time)
                open_elapsed = now - end_ts
                # Only apply short time-based jitter grace (80ms) if closure is already sustained (>= 0.35s);
                # normal blinks (< 0.35s) terminate immediately on reopen with zero artificial tail!
                if closed_so_far >= 0.35 and open_elapsed <= self.closure_grace_sec:
                    # Freeze displayed closure duration at last truly closed timestamp (don't count open time)
                    telemetry.closure_duration = round(closed_so_far, 2)
                    telemetry.is_closed = True
                else:
                    # Measure true physical closure duration (+ half frame period for discrete sampling)
                    past_dur = closed_so_far + min(dt, 0.05) * 0.5
                    if 0.05 <= past_dur <= self.max_normal_blink_sec:
                        self.total_blinks += 1
                        self.last_blink_duration_ms = round(past_dur * 1000.0, 1)
                        self.blink_timestamps.append(now)
                    elif past_dur >= critical_closure_sec:
                        self.microsleep_count += 1
                    self.closure_start_time = None
                    self.last_closed_ts = None
                    telemetry.closure_duration = 0.0
                    telemetry.is_closed = False
            else:
                telemetry.closure_duration = 0.0
                telemetry.is_closed = False

        # 6b. TIME-WEIGHTED PERCLOS & BPM
        perclos_pct = round(self.perclos_tracker.value, 1)
        telemetry.perclos_pct = perclos_pct
        self.last_perclos_pct = perclos_pct

        # PERCLOS alarm latch with warm-up coverage gate, hysteresis (<28% clear), and 30s cooldown
        perclos_audio_trigger = False
        if self.perclos_tracker.ready:
            if perclos_pct > 35.0 and (now - self._last_perclos_alarm_time) >= 30.0:
                self._perclos_alarm_latched = True
                self._last_perclos_alarm_time = now
                perclos_audio_trigger = True
            elif self._perclos_alarm_latched and perclos_pct < 28.0:
                self._perclos_alarm_latched = False
        else:
            self._perclos_alarm_latched = False

        bpm_cutoff = now - 60.0
        recent_blinks = [t for t in self.blink_timestamps if t >= bpm_cutoff]
        telemetry.blinks_per_min = float(len(recent_blinks))
        telemetry.total_blinks = self.total_blinks
        telemetry.microsleep_events = self.microsleep_count

        # 7. ORAL FATIGUE (MAR / YAWN DETECTION)
        mar = self._calculate_mar(landmarks, w, h)
        telemetry.mar = round(mar, 3)

        if mar >= self.mar_threshold:
            if self.yawn_start_time is None:
                self.yawn_start_time = now
            yawn_dur = now - self.yawn_start_time
            telemetry.yawn_duration = round(yawn_dur, 2)
            if yawn_dur >= self.yawn_duration_sec:
                telemetry.is_yawning = True
        else:
            if self.yawn_start_time is not None:
                past_dur = now - self.yawn_start_time
                if past_dur >= self.yawn_duration_sec:
                    self.yawn_count += 1
                self.yawn_start_time = None
            telemetry.is_yawning = False
            telemetry.yawn_duration = 0.0

        telemetry.yawn_count = self.yawn_count

        # 8. HEAD NODDING / DROOP DETECTION (Falling-Edge Counted)
        if pitch > 22.0:
            if self.head_nod_start_time is None:
                self.head_nod_start_time = now
            nod_dur = now - self.head_nod_start_time
            if nod_dur >= 1.20 and not self._head_nod_counted:
                self.head_droop_count += 1
                self._head_nod_counted = True
        elif pitch <= 18.0:
            self.head_nod_start_time = None
            self._head_nod_counted = False
        telemetry.head_droop_count = self.head_droop_count

        # 9. COMPOSITE DRIVER FATIGUE SCORE (Euro NCAP / Industrial DMS Formula)
        effective_perclos = telemetry.perclos_pct if self.perclos_tracker.ready else 0.0
        perclos_w = min(effective_perclos, 100.0) * 0.35
        closure_w = min(telemetry.closure_duration / max(critical_closure_sec, 0.5), 1.0) * 35.0
        yawn_w = min(self.yawn_count * 10.0 + (18.0 if telemetry.is_yawning else 0.0), 30.0)
        nod_w = min(self.head_droop_count * 15.0 + (15.0 if pitch > 20.0 else 0.0), 25.0)
        dist_w = min(telemetry.distraction_duration / max(distraction_threshold_sec, 0.5), 1.0) * 20.0 if telemetry.distraction_state == "DISTRACTED" else 0.0

        raw_index = int(np.clip(perclos_w + closure_w + yawn_w + nod_w + dist_w, 0, 100))
        telemetry.composite_fatigue_score = raw_index
        telemetry.fatigue_score = round(raw_index / 100.0, 2)

        # Fatigue Tiers: ALERT (0-39) | MODERATE (40-69) | CRITICAL (70-100)
        if raw_index >= 70 or telemetry.closure_duration >= critical_closure_sec or telemetry.distraction_duration >= distraction_threshold_sec:
            telemetry.fatigue_tier = "CRITICAL"
        elif raw_index >= 40 or self.yawn_count >= 2 or telemetry.is_yawning:
            telemetry.fatigue_tier = "MODERATE"
        else:
            telemetry.fatigue_tier = "ALERT"

        # 10. MULTI-HAZARD ALARM TRIGGERING WITH HYSTERESIS
        # 1) Micro-sleep Hazard: Continuous bilateral closure >= critical_closure_sec OR latched PERCLOS > 35%
        # 2) Prolonged Distraction Hazard: Head/gaze diverted >= distraction_threshold_sec
        # 3) Composite Fatigue Hazard: Tier == CRITICAL
        if telemetry.closure_duration >= critical_closure_sec:
            telemetry.alert_level = 3
            telemetry.alert_reason = "MICROSLEEP"
            self._audio_hold_until = max(self._audio_hold_until, now + 2.0)
            self.audio.set_level(3)
        elif self._perclos_alarm_latched:
            telemetry.alert_level = 3
            telemetry.alert_reason = "MICROSLEEP"
            if perclos_audio_trigger:
                self._audio_hold_until = max(self._audio_hold_until, now + 4.0)
            self.audio.set_level(3 if now < self._audio_hold_until else 0)
        elif telemetry.distraction_duration >= distraction_threshold_sec:
            telemetry.alert_level = 3
            telemetry.alert_reason = "EYE_DISTRACTION" if telemetry.is_eye_distracted else "DISTRACTION"
            self._audio_hold_until = max(self._audio_hold_until, now + 2.0)
            self.audio.set_level(3)
        elif telemetry.fatigue_tier == "CRITICAL":
            telemetry.alert_level = 3
            telemetry.alert_reason = "FATIGUE"
            self._audio_hold_until = max(self._audio_hold_until, now + 2.0)
            self.audio.set_level(3)
        elif telemetry.fatigue_tier == "MODERATE" or telemetry.closure_duration >= warning_closure_sec or telemetry.distraction_duration >= 1.20:
            telemetry.alert_level = 2
            telemetry.alert_reason = "COFFEE_ADVISORY" if (telemetry.is_yawning or self.yawn_count >= 2) else "WARNING"
            self.audio.set_level(3 if now < self._audio_hold_until else 0)
        elif (self.perclos_tracker.ready and telemetry.perclos_pct > 15.0) or pitch > 18.0 or telemetry.distraction_state == "MIRROR CHECK":
            telemetry.alert_level = 1
            telemetry.alert_reason = "ADVISORY"
            self.audio.set_level(3 if now < self._audio_hold_until else 0)
        else:
            telemetry.alert_level = 0
            telemetry.alert_reason = "NOMINAL"
            self.audio.set_level(3 if now < self._audio_hold_until else 0)

    def _handle_no_face_detected(self, telemetry: TelemetrySnapshot, now: float):
        # Expire stale CNN probabilities immediately on face loss (fixes M2)
        self.neural_engine.reset()

        if self.face_lost_since is None:
            self.face_lost_since = now
            self._drowsy_before_face_loss = (
                (self.closure_start_time is not None)
                or (self.perclos_tracker.ready and self.last_perclos_pct > 20.0)
                or self._perclos_alarm_latched
            )

        lost_dur = now - self.face_lost_since
        telemetry.distraction_duration = 0.0
        telemetry.distraction_state = "UNKNOWN"
        telemetry.eye_gaze_h = 0.0
        telemetry.eye_gaze_v = 0.0
        telemetry.eye_gaze_sector = "UNKNOWN"
        telemetry.is_eye_distracted = False
        telemetry.perclos_pct = round(self.perclos_tracker.value, 1)

        # Grace window: preserve active closure timer & siren across brief tracking dropouts (fixes M3)
        if lost_dur < self.FACE_LOSS_GRACE_SEC:
            if self.closure_start_time is not None:
                closure_dur = now - self.closure_start_time
                telemetry.closure_duration = round(closure_dur, 2)
                telemetry.is_closed = True
                if closure_dur >= self.critical_closure_sec:
                    telemetry.alert_level = 3
                    telemetry.alert_reason = "MICROSLEEP"
                    self.audio.set_level(3)
                    return
            telemetry.alert_level = 1
            telemetry.alert_reason = "TRACKING_DROPOUT"
            self.audio.set_level(3 if now < self._audio_hold_until else 0)
            return

        # Past grace window: escalate if driver was drowsy before face slump/loss
        telemetry.is_closed = False
        telemetry.closure_duration = 0.0
        self.closure_start_time = None
        self.last_closed_ts = None
        self.head_away_start_time = None
        self.consecutive_open_frames = 0

        if lost_dur >= self.FACE_LOSS_ALARM_SEC and self._drowsy_before_face_loss:
            telemetry.alert_level = 3
            telemetry.alert_reason = "FACE_LOST_WHILE_DROWSY"
            self.audio.set_level(3)
        else:
            telemetry.alert_level = 2
            telemetry.alert_reason = "NO_FACE"
            self.audio.set_level(3 if now < self._audio_hold_until else 0)
