"""
Test RGB Webcam - Real-Time Eye State Detection with ConvNeXt-Tiny & MediaPipe
=============================================================================
Features:
1. Temporal Debouncing (No Blink Alarms):
   - Rolling 60-second timestamped buffer (collections.deque).
   - Eye-closure condition: Frame ONLY counts as Closed when both R_eye AND L_eye are closed (AND logic).
   - Triggers an ALARM event ONLY IF:
     * PERCLOS (percentage of Close-Eyes frames in last 60s) > 35%, OR
     * Eyes remain continuously closed for >= 2.0 seconds.
   - 5-second cooldown between alarm events so continuous closure = 1 event.
2. Two Evaluation Modes:
   - Calibration/RGB Sanity Mode (Press 'r'):
     * Prompt user to keep eyes OPEN and press 'o' to capture 100 frames.
     * Prompt user to keep eyes CLOSED and press 'c' to capture 100 frames.
     * Computes & prints the 2x2 Confusion Matrix ([[TN, FP], [FN, TP]]) and RGB Accuracy.
   - 10-Minute Awake Session Mode (Press 's'):
     * 10-minute live session timer (600s) during normal work.
     * Tracks and prints total count of debounced ALARM events at the end.
"""

import sys
import os
import time
import math
import threading
import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import models

from sentinel_engine import (
    PerclosTracker,
    SentinelPipelineWorker,
    preprocess_eye_crop,
    downscale_preserving_aspect,
)

try:
    import mediapipe as mp
except ImportError:
    print("[Error] MediaPipe is not installed. Run: pip install mediapipe")
    sys.exit(1)

try:
    import winsound
    HAS_WINSOUND = True
except Exception:
    HAS_WINSOUND = False


# ============================================================================
# AUDIO ALARM HELPER (NON-BLOCKING DAEMON)
# ============================================================================

def trigger_audio_alarm():
    """Plays an urgent non-blocking dual-tone alarm beep if on Windows."""
    if not HAS_WINSOUND:
        return

    def _beep():
        try:
            winsound.Beep(2600, 120)
            time.sleep(0.04)
            winsound.Beep(3200, 160)
        except Exception:
            pass

    threading.Thread(target=_beep, daemon=True).start()


# ============================================================================
# 1. MODEL INITIALIZATION & LOADING
# ============================================================================

def build_convnext_model(weights_path: str = "drowsiness_model_convnext.pth", device: torch.device = None):
    """
    Initializes ConvNeXt-Tiny with a 2-class head matching the training configuration
    and loads weights from the checkpoint.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if not os.path.exists(weights_path):
        raise FileNotFoundError(
            f"Checkpoint file '{weights_path}' not found in current directory. "
            "Please ensure drowsiness_model_convnext.pth exists."
        )

    print(f"[Sentinel] Building ConvNeXt-Tiny architecture...", flush=True)
    model = models.convnext_tiny(weights=None)
    in_features = model.classifier[2].in_features
    model.classifier[2] = nn.Linear(in_features, 2)

    print(f"[Sentinel] Loading weights from '{weights_path}' onto {device}...", flush=True)
    state_dict = torch.load(weights_path, map_location=device)
    model.load_state_dict(state_dict)
    model = model.to(device)
    model.eval()

    return model, device


# ============================================================================
# 2. EYE CROPPING VIA MEDIAPIPE FACE MESH
# ============================================================================

# Landmark indices for eyes in MediaPipe Face Mesh (468 landmarks) on a MIRRORED webcam frame (cv2.flip(frame, 1)):
# Image Left (x < 0.5)  = User's physical LEFT eye:  [33, 160, 158, 133, 153, 144]
# Image Right (x > 0.5) = User's physical RIGHT eye: [362, 385, 387, 263, 373, 380]
LEFT_EYE_INDICES = SentinelPipelineWorker.IMAGE_LEFT_EYE_INDICES
RIGHT_EYE_INDICES = SentinelPipelineWorker.IMAGE_RIGHT_EYE_INDICES


def extract_eye_crop(frame: np.ndarray, landmarks, indices: list, pad_scale: float = 0.22):
    """
    Extracts a square bounding box around the specified eye landmarks with padding.
    Returns: (crop_image, (x1, y1, x2, y2))
    """
    h, w = frame.shape[:2]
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

    if (x2 - x1 < 10) or (y2 - y1 < 10):
        return None, (0, 0, 0, 0)

    crop = frame[y1:y2, x1:x2]
    return crop, (x1, y1, x2, y2)


# ============================================================================
# 3. WEBCAM INITIALIZATION HELPER
# ============================================================================

def init_webcam(camera_index: int = 0):
    """Opens the webcam using DirectShow on Windows first, requesting MJPG for full 30 FPS."""
    cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        cap = cv2.VideoCapture(camera_index)

    if not cap.isOpened():
        raise RuntimeError(
            f"Could not open webcam at index {camera_index}. "
            "Please check if another application (e.g. Zoom, Teams, browser) is using the camera."
        )

    try:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    except Exception:
        pass
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 30)
    try:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    except Exception:
        pass

    return cap


# ============================================================================
# 4. MAIN DETECTION & EVALUATION MODES LOOP
# ============================================================================

def main():
    print("=" * 75)
    print("SENTINEL // REAL-TIME RGB WEBCAM EYE STATE & DEBOUNCING DETECTOR")
    print("=" * 75)

    # Device and Model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        print(f"[Device] GPU Active: {torch.cuda.get_device_name(0)}")
    else:
        print(f"[Device] Running on CPU")

    checkpoint_file = "drowsiness_model_convnext.pth"
    model, device = build_convnext_model(checkpoint_file, device)
    is_cuda = (device.type == "cuda")
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
    norm_mean = torch.tensor([0.485, 0.456, 0.406], device=device, dtype=torch.float32).view(1, 3, 1, 1)
    norm_std = torch.tensor([0.229, 0.224, 0.225], device=device, dtype=torch.float32).view(1, 3, 1, 1)

    # MediaPipe Face Mesh
    mp_face_mesh = mp.solutions.face_mesh
    face_mesh = mp_face_mesh.FaceMesh(
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )

    # Webcam
    print("\n[Sentinel] Opening camera (cv2.VideoCapture(0))...")
    cap = init_webcam(camera_index=0)
    print("[Sentinel] Camera online! Sentinel engine active.")
    print("=" * 75)
    print("KEYBOARD CONTROLS:")
    print("  [r] Calibration / RGB Sanity Mode (100 Open + 100 Closed evaluations)")
    print("  [s] Toggle 10-Minute Awake Session Mode (600s debounced alarm tracking)")
    print("  [q] / [ESC] Quit application")
    print("=" * 75 + "\n")

    # Class mapping from training: Index 0 = Close-Eyes, Index 1 = Open-Eyes
    CLASS_CLOSE = 0
    CLASS_OPEN = 1

    # ------------------------------------------------------------------------
    # State Tracking: Rolling 60s Time-Weighted PERCLOS, Blinks & Phone Gaze
    # ------------------------------------------------------------------------
    perclos_tracker = PerclosTracker(window_sec=60.0, min_coverage_sec=30.0)
    closure_start_time = None
    last_closed_ts = None
    continuous_closed_sec = 0.0
    perclos_pct = 0.0
    total_blinks = 0
    last_blink_ms = 0.0
    MAX_NORMAL_BLINK_SEC = 0.45

    # Phone / Downward-Glance Distraction Tracking
    gaze_v_smooth = 0.0
    phone_start_time = None
    phone_glance_sec = 0.0
    phone_hold_until = 0.0
    PHONE_DISTRACTION_THRESHOLD_SEC = 1.8

    total_alarm_events = 0
    last_alarm_time = -999.0
    last_alarm_reason = ""
    ALARM_COOLDOWN_SEC = 5.0
    PERCLOS_THRESHOLD_PCT = 35.0
    CONTINUOUS_CLOSURE_THRESHOLD_SEC = 2.0

    # ------------------------------------------------------------------------
    # Evaluation Mode State Machines
    # ------------------------------------------------------------------------
    # Sanity Mode States: 'IDLE', 'WAIT_OPEN', 'REC_OPEN', 'WAIT_CLOSE', 'REC_CLOSE', 'DONE'
    sanity_state = "IDLE"
    sanity_open_samples = []    # List of (ground_truth=1, pred)
    sanity_close_samples = []   # List of (ground_truth=0, pred)
    sanity_results = None

    # 10-Minute Awake Session Mode
    session_active = False
    session_start_time = 0.0
    SESSION_DURATION_SEC = 600.0  # 10 minutes
    session_alarm_count = 0
    session_total_frames = 0
    session_max_perclos = 0.0
    session_longest_closure = 0.0
    session_last_log_time = 0.0
    session_summary = None

    # Video Loop Counters
    frame_count = 0
    fps = 0.0
    prev_time = time.monotonic()
    last_overall_state = ""

    try:
        while True:
            ret, frame = cap.read()
            curr_time = time.monotonic()
            if not ret or frame is None:
                print("[Sentinel] Waiting for camera stream...", flush=True)
                time.sleep(0.02)
                continue

            frame_count += 1

            # Mirror horizontally for natural webcam user experience
            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]

            # Time-constant FPS EMA
            dt = max(curr_time - prev_time, 1e-4)
            prev_time = curr_time
            alpha_fps = 1.0 - math.exp(-dt / 0.35)
            fps = (1.0 - alpha_fps) * fps + alpha_fps * (1.0 / dt) if fps > 0 else (1.0 / dt)

            # Downscale preserving aspect ratio for fast MediaPipe FaceMesh
            small_frame = downscale_preserving_aspect(frame, max_side=640)
            rgb_small = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)
            results = face_mesh.process(rgb_small)

            detected_eyes = False
            left_state = "UNKNOWN"
            right_state = "UNKNOWN"
            left_conf = 0.0
            right_conf = 0.0
            overall_state = "NO FACE"
            is_closed_frame = False
            is_phone_glance = False
            pred_class = CLASS_OPEN
            head_pitch = 0.0

            crop_l_bgr = None
            crop_r_bgr = None

            if results.multi_face_landmarks:
                landmarks = results.multi_face_landmarks[0].landmark

                # Head pitch & optical vertical gaze (explicitly accounting for cv2.flip(frame, 1))
                head_pitch, _, _ = SentinelPipelineWorker._estimate_head_pose(landmarks, w, h, mirrored=True)
                ear_l = SentinelPipelineWorker._calculate_ear(landmarks, LEFT_EYE_INDICES, w, h)
                ear_r = SentinelPipelineWorker._calculate_ear(landmarks, RIGHT_EYE_INDICES, w, h)
                _, l_gv, _, r_gv = SentinelPipelineWorker._calculate_eye_gaze_offsets(landmarks, w, h, mirrored=True)
                raw_gv = 0.5 * (l_gv + r_gv)

                eyes_open_for_gaze = min(ear_l, ear_r) > 0.12
                if eyes_open_for_gaze:
                    alpha_g = 1.0 - math.exp(-min(dt, 0.25) / 0.10)
                    gaze_v_smooth = (1.0 - alpha_g) * gaze_v_smooth + alpha_g * raw_gv

                is_phone_glance = (
                    (head_pitch > 13.0 and gaze_v_smooth > 0.28)
                    or (head_pitch > 19.0)
                    or (eyes_open_for_gaze and gaze_v_smooth > 0.38)
                )
                if is_phone_glance:
                    phone_hold_until = curr_time + 0.60
                is_downward_glance = is_phone_glance or (curr_time < phone_hold_until and head_pitch > 11.0)

                # Extract crops for both eyes (mirrored: Image Left = Left Eye, Image Right = Right Eye)
                crop_l, box_l = extract_eye_crop(frame, landmarks, LEFT_EYE_INDICES)
                crop_r, box_r = extract_eye_crop(frame, landmarks, RIGHT_EYE_INDICES)

                if crop_l is not None and crop_r is not None:
                    detected_eyes = True
                    crop_l_bgr = crop_l
                    crop_r_bgr = crop_r

                    # Fast OpenCV/NumPy MRL-aligned preprocessing (Gray + CLAHE + 224x224) + FP16 GPU
                    proc_l = preprocess_eye_crop(crop_l, size=224, clahe=clahe)
                    proc_r = preprocess_eye_crop(crop_r, size=224, clahe=clahe)
                    b_np = np.stack([proc_l, proc_r])

                    batch = torch.from_numpy(b_np).permute(0, 3, 1, 2).to(
                        device, dtype=torch.float32, non_blocking=is_cuda
                    )
                    batch.div_(255.0).sub_(norm_mean).div_(norm_std)

                    with torch.inference_mode():
                        if is_cuda:
                            with torch.amp.autocast('cuda', dtype=torch.float16):
                                outputs = model(batch)
                        else:
                            outputs = model(batch)
                        probs = torch.softmax(outputs, dim=1).cpu().numpy()

                    # When looking down at phone, require stronger CNN closed confidence (0.72)
                    # so drooping downward eyelids don't trigger false closed-eye detections
                    close_prob_thresh = 0.72 if is_downward_glance else 0.50

                    # Left Eye: [P(Close), P(Open)]
                    p_l_close = float(probs[0, CLASS_CLOSE])
                    p_l_open = float(probs[0, CLASS_OPEN])
                    if p_l_close > close_prob_thresh:
                        left_state = "CLOSED"
                        left_conf = p_l_close * 100.0
                    else:
                        left_state = "OPEN"
                        left_conf = p_l_open * 100.0

                    # Right Eye: [P(Close), P(Open)]
                    p_r_close = float(probs[1, CLASS_CLOSE])
                    p_r_open = float(probs[1, CLASS_OPEN])
                    if p_r_close > close_prob_thresh:
                        right_state = "CLOSED"
                        right_conf = p_r_close * 100.0
                    else:
                        right_state = "OPEN"
                        right_conf = p_r_open * 100.0

                    # AND logic: Frame only counts as Closed when BOTH R_eye and L_eye are closed
                    is_closed_frame = (left_state == "CLOSED" and right_state == "CLOSED")
                    pred_class = CLASS_CLOSE if is_closed_frame else CLASS_OPEN

                    if is_closed_frame:
                        overall_state = "EYES CLOSED"
                    elif is_phone_glance:
                        overall_state = "LOOKING DOWN (PHONE)"
                    elif left_state == "CLOSED" or right_state == "CLOSED":
                        overall_state = "EYES OPEN (Asymmetric Glance)"
                    else:
                        overall_state = "EYES OPEN"

                    # Draw Bounding Boxes on HUD
                    color_l = (0, 0, 255) if left_state == "CLOSED" else (0, 255, 0)
                    cv2.rectangle(frame, (box_l[0], box_l[1]), (box_l[2], box_l[3]), color_l, 2)
                    cv2.putText(
                        frame, f"L: {left_state} {left_conf:.0f}%",
                        (box_l[0], max(20, box_l[1] - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.50, color_l, 2
                    )

                    color_r = (0, 0, 255) if right_state == "CLOSED" else (0, 255, 0)
                    cv2.rectangle(frame, (box_r[0], box_r[1]), (box_r[2], box_r[3]), color_r, 2)
                    cv2.putText(
                        frame, f"R: {right_state} {right_conf:.0f}%",
                        (box_r[0], max(20, box_r[1] - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.50, color_r, 2
                    )

            # ----------------------------------------------------------------
            # Feature 1: Temporal Debouncing & Rolling 60s Buffer (No Blink Alarms)
            # ----------------------------------------------------------------
            if detected_eyes:
                # 1. Update rolling 60-second time-weighted PERCLOS tracker
                perclos_pct = perclos_tracker.update(curr_time, is_closed_frame)

                # 2. Continuous eye closure & crisp natural blink tracking
                if is_closed_frame:
                    if closure_start_time is None:
                        closure_start_time = curr_time
                    last_closed_ts = curr_time
                    continuous_closed_sec = curr_time - closure_start_time
                else:
                    if closure_start_time is not None:
                        end_ts = last_closed_ts if last_closed_ts is not None else closure_start_time
                        blink_dur = max(0.0, end_ts - closure_start_time) + min(dt, 0.05) * 0.5
                        if 0.05 <= blink_dur <= MAX_NORMAL_BLINK_SEC:
                            total_blinks += 1
                            last_blink_ms = round(blink_dur * 1000.0, 1)
                    closure_start_time = None
                    last_closed_ts = None
                    continuous_closed_sec = 0.0

                # 2b. Phone / Downward-Glance Distraction Timer
                if is_phone_glance and not is_closed_frame:
                    if phone_start_time is None:
                        phone_start_time = curr_time
                    phone_glance_sec = curr_time - phone_start_time
                else:
                    phone_start_time = None
                    phone_glance_sec = 0.0

                # 3. Alarm trigger conditions:
                #    - Eyes continuously closed for >= 2.0 seconds, OR
                #    - PERCLOS > 35% over the 60s window (after 30s warm-up coverage), OR
                #    - Phone / downward distraction >= 1.8 seconds
                alarm_condition = False
                current_reason = ""

                if continuous_closed_sec >= CONTINUOUS_CLOSURE_THRESHOLD_SEC:
                    alarm_condition = True
                    current_reason = f"Continuous Closure >= {CONTINUOUS_CLOSURE_THRESHOLD_SEC:.1f}s ({continuous_closed_sec:.1f}s)"
                elif perclos_tracker.ready and perclos_pct > PERCLOS_THRESHOLD_PCT:
                    alarm_condition = True
                    current_reason = f"PERCLOS > {PERCLOS_THRESHOLD_PCT:.0f}% ({perclos_pct:.1f}%)"
                elif phone_glance_sec >= PHONE_DISTRACTION_THRESHOLD_SEC:
                    alarm_condition = True
                    current_reason = f"PHONE DISTRACTION >= {PHONE_DISTRACTION_THRESHOLD_SEC:.1f}s ({phone_glance_sec:.1f}s)"

                # 4. Debounced 5-second cooldown
                if alarm_condition:
                    if (curr_time - last_alarm_time) >= ALARM_COOLDOWN_SEC:
                        total_alarm_events += 1
                        last_alarm_time = curr_time
                        last_alarm_reason = current_reason
                        trigger_audio_alarm()
                        print(
                            f"\n🚨 [DEBOUNCED ALARM #{total_alarm_events}] {current_reason} "
                            f"at {time.strftime('%H:%M:%S')}",
                            flush=True
                        )
                        if session_active:
                            session_alarm_count += 1
            else:
                closure_start_time = None
                continuous_closed_sec = 0.0

            # ----------------------------------------------------------------
            # Feature 2.1: Calibration / RGB Sanity Mode State Machine
            # ----------------------------------------------------------------
            if sanity_state == "REC_OPEN" and detected_eyes:
                sanity_open_samples.append((CLASS_OPEN, pred_class))
                if len(sanity_open_samples) >= 100:
                    sanity_state = "WAIT_CLOSE"
                    trigger_audio_alarm()
                    print("\n" + "=" * 75)
                    print("[Sanity] Step 1 Complete: 100 OPEN frames captured!")
                    print("Step 2: Now CLOSE your eyes and keep them closed.")
                    print("Press 'c' to start capturing 100 CLOSED frames.")
                    print("=" * 75 + "\n", flush=True)

            elif sanity_state == "REC_CLOSE" and detected_eyes:
                sanity_close_samples.append((CLASS_CLOSE, pred_class))
                if len(sanity_close_samples) >= 100:
                    sanity_state = "DONE"
                    trigger_audio_alarm()

                    # Compute 2x2 Confusion Matrix and RGB Accuracy
                    # target: CLASS_CLOSE (0), CLASS_OPEN (1)
                    # Positive = Close-Eyes (0), Negative = Open-Eyes (1)
                    tn = sum(1 for (tgt, prd) in sanity_open_samples if tgt == CLASS_OPEN and prd == CLASS_OPEN)
                    fp = sum(1 for (tgt, prd) in sanity_open_samples if tgt == CLASS_OPEN and prd == CLASS_CLOSE)
                    fn = sum(1 for (tgt, prd) in sanity_close_samples if tgt == CLASS_CLOSE and prd == CLASS_OPEN)
                    tp = sum(1 for (tgt, prd) in sanity_close_samples if tgt == CLASS_CLOSE and prd == CLASS_CLOSE)

                    total_eval = len(sanity_open_samples) + len(sanity_close_samples)
                    accuracy = ((tp + tn) / total_eval * 100.0) if total_eval > 0 else 0.0
                    precision = (tp / (tp + fp) * 100.0) if (tp + fp) > 0 else 0.0
                    recall = (tp / (tp + fn) * 100.0) if (tp + fn) > 0 else 0.0

                    sanity_results = {
                        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
                        "accuracy": accuracy, "precision": precision, "recall": recall
                    }

                    # Print formatted Confusion Matrix and Summary
                    print("\n" + "=" * 75)
                    print("CALIBRATION / RGB SANITY MODE RESULTS (200 SAMPLES)")
                    print("=" * 75)
                    print("2x2 Confusion Matrix ([[TN, FP], [FN, TP]]):")
                    print(f"  [[ {tn:>4}, {fp:>4} ],")
                    print(f"   [ {fn:>4}, {tp:>4} ]]\n")
                    print(f"True Negatives  (TN - Ground Truth Open, Pred Open):   {tn:>4} / 100 ({tn}%)")
                    print(f"False Positives (FP - Ground Truth Open, Pred Close):  {fp:>4} / 100 ({fp}%)")
                    print(f"False Negatives (FN - Ground Truth Close, Pred Open):  {fn:>4} / 100 ({fn}%)")
                    print(f"True Positives  (TP - Ground Truth Close, Pred Close): {tp:>4} / 100 ({tp}%)")
                    print(f"\nRGB Sanity Accuracy:     {accuracy:.2f}%")
                    print(f"Precision (Close-Eyes):  {precision:.2f}%")
                    print(f"Recall (Close-Eyes):     {recall:.2f}%")
                    print("=" * 75)
                    print("Press 'r' to dismiss results and return to normal monitoring.\n", flush=True)

            # ----------------------------------------------------------------
            # Feature 2.2: 10-Minute Awake Session Mode State Tracking
            # ----------------------------------------------------------------
            if session_active:
                session_total_frames += 1
                if perclos_pct > session_max_perclos:
                    session_max_perclos = perclos_pct
                if continuous_closed_sec > session_longest_closure:
                    session_longest_closure = continuous_closed_sec

                elapsed_session_sec = curr_time - session_start_time
                remaining_session_sec = max(0.0, SESSION_DURATION_SEC - elapsed_session_sec)

                # Periodic terminal log every 30 seconds
                if curr_time - session_last_log_time >= 30.0:
                    session_last_log_time = curr_time
                    mins = int(elapsed_session_sec // 60)
                    secs = int(elapsed_session_sec % 60)
                    print(
                        f"[10-Min Session] Elapsed: {mins:02d}:{secs:02d} / 10:00 | "
                        f"Debounced Alarms: {session_alarm_count} | "
                        f"PERCLOS: {perclos_pct:.1f}% | FPS: {fps:.1f}",
                        flush=True
                    )

                # Check for 10-minute completion
                if remaining_session_sec <= 0:
                    session_active = False
                    trigger_audio_alarm()
                    session_summary = {
                        "duration_sec": elapsed_session_sec,
                        "total_frames": session_total_frames,
                        "alarm_count": session_alarm_count,
                        "max_perclos": session_max_perclos,
                        "longest_closure": session_longest_closure
                    }

                    print("\n" + "=" * 75)
                    print("10-MINUTE AWAKE SESSION BENCHMARK COMPLETE")
                    print("=" * 75)
                    print(f"Total Duration:        {elapsed_session_sec:.1f}s (10m 00s)")
                    print(f"Total Frames Analyzed: {session_total_frames:,}")
                    print(f"Debounced ALARM Count: {session_alarm_count} event(s)")
                    print(f"Max 60s PERCLOS:       {session_max_perclos:.1f}%")
                    print(f"Longest Eye Closure:   {session_longest_closure:.2f}s")
                    if session_alarm_count == 0:
                        print("Verdict:               PERFECT (Zero false alarms during normal awake work)")
                    else:
                        print(f"Verdict:               {session_alarm_count} alarm event(s) registered")
                    print("=" * 75 + "\n", flush=True)

            # ----------------------------------------------------------------
            # Regular Terminal Output (Throttled & Formatted)
            # ----------------------------------------------------------------
            state_changed = (overall_state != last_overall_state)
            if ((frame_count % 15 == 0) or state_changed) and (sanity_state == "IDLE"):
                if detected_eyes:
                    status_badge = f"\033[91m[ {overall_state} ]\033[0m" if "CLOSED" in overall_state else f"\033[92m[ {overall_state} ]\033[0m"
                    print(
                        f"[Frame {frame_count:05d}] {status_badge:<32} | "
                        f"PERCLOS(60s): {perclos_pct:>4.1f}% | "
                        f"Closed: {continuous_closed_sec:>3.1f}s | "
                        f"Alarms: {total_alarm_events} | "
                        f"FPS: {fps:>4.1f}",
                        flush=True
                    )
                else:
                    print(f"[Frame {frame_count:05d}] [ NO FACE DETECTED ] | FPS: {fps:>4.1f}", flush=True)
                last_overall_state = overall_state

            # ----------------------------------------------------------------
            # Graphical HUD Overlays
            # ----------------------------------------------------------------
            # 1. Top Banner
            banner_h = 60
            cv2.rectangle(frame, (0, 0), (w, banner_h), (25, 25, 25), -1)
            cv2.line(frame, (0, banner_h), (w, banner_h), (60, 60, 60), 1)

            # Status Indicator
            if "CLOSED" in overall_state:
                status_color = (0, 50, 255)   # Red
            elif "PHONE" in overall_state:
                status_color = (0, 180, 255)  # Amber
            elif "OPEN" in overall_state:
                status_color = (0, 230, 50)   # Green
            else:
                status_color = (160, 160, 160)

            cv2.putText(
                frame, f"SENTINEL // {overall_state}",
                (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.72, status_color, 2
            )

            # Live Metrics Tag
            perclos_color = (0, 50, 255) if perclos_pct > PERCLOS_THRESHOLD_PCT else (200, 200, 200)
            metrics_tag = (
                f"PERCLOS: {perclos_pct:.1f}% | "
                f"Blinks: {total_blinks} ({last_blink_ms:.0f}ms) | "
                f"Alarms: {total_alarm_events} | "
                f"{fps:.1f} FPS"
            )
            cv2.putText(
                frame, metrics_tag,
                (w - 580, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.48, perclos_color, 1
            )

            # 2. Active Alarm Visual Flash (lasts 2.5s after alarm)
            if (curr_time - last_alarm_time) < 2.5:
                alarm_box_w, alarm_box_h = 680, 50
                ax1 = (w - alarm_box_w) // 2
                ay1 = banner_h + 15
                cv2.rectangle(frame, (ax1, ay1), (ax1 + alarm_box_w, ay1 + alarm_box_h), (0, 0, 220), -1)
                cv2.rectangle(frame, (ax1, ay1), (ax1 + alarm_box_w, ay1 + alarm_box_h), (255, 255, 255), 2)
                cv2.putText(
                    frame, f"*** ALARM EVENT: {last_alarm_reason} ***",
                    (ax1 + 20, ay1 + 33), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (255, 255, 255), 2
                )

            # 3. 10-Minute Awake Session Mode HUD Panel
            if session_active:
                rem_s = max(0.0, SESSION_DURATION_SEC - (curr_time - session_start_time))
                s_mins = int(rem_s // 60)
                s_secs = int(rem_s % 60)

                sess_box_w, sess_box_h = 420, 36
                sx1 = 20
                sy1 = banner_h + 15
                cv2.rectangle(frame, (sx1, sy1), (sx1 + sess_box_w, sy1 + sess_box_h), (40, 20, 0), -1)
                cv2.rectangle(frame, (sx1, sy1), (sx1 + sess_box_w, sy1 + sess_box_h), (0, 165, 255), 1)

                sess_txt = f"10-MIN SESSION: {s_mins:02d}:{s_secs:02d} left | Alarms: {session_alarm_count}"
                cv2.putText(frame, sess_txt, (sx1 + 12, sy1 + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 255), 2)

            elif session_summary is not None:
                # Session completion card
                sess_box_w, sess_box_h = 450, 40
                sx1 = 20
                sy1 = banner_h + 15
                cv2.rectangle(frame, (sx1, sy1), (sx1 + sess_box_w, sy1 + sess_box_h), (0, 50, 0), -1)
                cv2.rectangle(frame, (sx1, sy1), (sx1 + sess_box_w, sy1 + sess_box_h), (0, 255, 100), 1)
                done_txt = f"SESSION COMPLETE: {session_summary['alarm_count']} Alarms across 10m"
                cv2.putText(frame, done_txt, (sx1 + 12, sy1 + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

            # 4. Calibration / RGB Sanity Mode HUD Prompts & Overlays
            if sanity_state == "WAIT_OPEN":
                # Prompt to open eyes and press 'o'
                card_w, card_h = 640, 50
                cx1 = (w - card_w) // 2
                cy1 = banner_h + 15
                cv2.rectangle(frame, (cx1, cy1), (cx1 + card_w, cy1 + card_h), (0, 80, 180), -1)
                cv2.rectangle(frame, (cx1, cy1), (cx1 + card_w, cy1 + card_h), (255, 255, 255), 2)
                cv2.putText(
                    frame, "[SANITY MODE] Keep eyes OPEN -> Press 'O' to capture",
                    (cx1 + 15, cy1 + 33), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (255, 255, 255), 2
                )

            elif sanity_state == "REC_OPEN":
                # Progress bar for Open frames
                card_w, card_h = 640, 60
                cx1 = (w - card_w) // 2
                cy1 = banner_h + 15
                cv2.rectangle(frame, (cx1, cy1), (cx1 + card_w, cy1 + card_h), (20, 20, 20), -1)
                cv2.rectangle(frame, (cx1, cy1), (cx1 + card_w, cy1 + card_h), (0, 200, 255), 2)

                count = len(sanity_open_samples)
                pct = count / 100.0
                cv2.putText(
                    frame, f"Capturing OPEN Frames: {count} / 100 ({count}%)",
                    (cx1 + 15, cy1 + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 255), 2
                )
                # Progress bar
                cv2.rectangle(frame, (cx1 + 15, cy1 + 36), (cx1 + card_w - 15, cy1 + 48), (50, 50, 50), -1)
                cv2.rectangle(frame, (cx1 + 15, cy1 + 36), (cx1 + 15 + int((card_w - 30) * pct), cy1 + 48), (0, 230, 50), -1)

            elif sanity_state == "WAIT_CLOSE":
                # Prompt to close eyes and press 'c'
                card_w, card_h = 640, 50
                cx1 = (w - card_w) // 2
                cy1 = banner_h + 15
                cv2.rectangle(frame, (cx1, cy1), (cx1 + card_w, cy1 + card_h), (0, 50, 180), -1)
                cv2.rectangle(frame, (cx1, cy1), (cx1 + card_w, cy1 + card_h), (255, 255, 255), 2)
                cv2.putText(
                    frame, "[SANITY MODE] CLOSE your eyes -> Press 'C' to capture",
                    (cx1 + 15, cy1 + 33), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (255, 255, 255), 2
                )

            elif sanity_state == "REC_CLOSE":
                # Progress bar for Closed frames
                card_w, card_h = 640, 60
                cx1 = (w - card_w) // 2
                cy1 = banner_h + 15
                cv2.rectangle(frame, (cx1, cy1), (cx1 + card_w, cy1 + card_h), (20, 20, 20), -1)
                cv2.rectangle(frame, (cx1, cy1), (cx1 + card_w, cy1 + card_h), (0, 100, 255), 2)

                count = len(sanity_close_samples)
                pct = count / 100.0
                cv2.putText(
                    frame, f"Capturing CLOSED Frames: {count} / 100 ({count}%)",
                    (cx1 + 15, cy1 + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 100, 255), 2
                )
                # Progress bar
                cv2.rectangle(frame, (cx1 + 15, cy1 + 36), (cx1 + card_w - 15, cy1 + 48), (50, 50, 50), -1)
                cv2.rectangle(frame, (cx1 + 15, cy1 + 36), (cx1 + 15 + int((card_w - 30) * pct), cy1 + 48), (0, 50, 255), -1)

            elif sanity_state == "DONE" and sanity_results is not None:
                # Overlay showing 2x2 matrix and accuracy
                res_w, res_h = 560, 190
                rx1 = (w - res_w) // 2
                ry1 = (h - res_h) // 2
                cv2.rectangle(frame, (rx1, ry1), (rx1 + res_w, ry1 + res_h), (15, 15, 15), -1)
                cv2.rectangle(frame, (rx1, ry1), (rx1 + res_w, ry1 + res_h), (0, 220, 255), 2)

                cv2.putText(frame, "RGB SANITY EVALUATION RESULTS (200 SAMPLES)", (rx1 + 20, ry1 + 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.60, (0, 220, 255), 2)

                m_txt1 = f"Confusion Matrix: [[TN={sanity_results['tn']}, FP={sanity_results['fp']}], [FN={sanity_results['fn']}, TP={sanity_results['tp']}]]"
                cv2.putText(frame, m_txt1, (rx1 + 20, ry1 + 65), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1)

                m_txt2 = f"RGB Accuracy: {sanity_results['accuracy']:.2f}%"
                cv2.putText(frame, m_txt2, (rx1 + 20, ry1 + 100), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 100), 2)

                m_txt3 = f"Precision: {sanity_results['precision']:.2f}% | Recall: {sanity_results['recall']:.2f}%"
                cv2.putText(frame, m_txt3, (rx1 + 20, ry1 + 135), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (200, 200, 200), 1)

                cv2.putText(frame, "Press 'R' to dismiss and resume", (rx1 + 20, ry1 + 168),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (160, 160, 160), 1)

            # 5. Picture-in-picture eye patch thumbnails (bottom-right)
            if crop_l_bgr is not None and crop_r_bgr is not None:
                try:
                    thumb_size = 85
                    thumb_r = cv2.resize(crop_r_bgr, (thumb_size, thumb_size))
                    thumb_l = cv2.resize(crop_l_bgr, (thumb_size, thumb_size))

                    cv2.rectangle(thumb_r, (0, 0), (thumb_size - 1, thumb_size - 1), color_r, 2)
                    cv2.rectangle(thumb_l, (0, 0), (thumb_size - 1, thumb_size - 1), color_l, 2)

                    # Place L Eye on left slot, R Eye on right slot to match mirrored video
                    inset_y = h - thumb_size - 25
                    inset_x_l = w - (2 * thumb_size) - 30
                    inset_x_r = w - thumb_size - 20

                    frame[inset_y:inset_y + thumb_size, inset_x_l:inset_x_l + thumb_size] = thumb_l
                    frame[inset_y:inset_y + thumb_size, inset_x_r:inset_x_r + thumb_size] = thumb_r

                    cv2.putText(frame, "L Eye", (inset_x_l + 5, inset_y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (255, 255, 255), 1)
                    cv2.putText(frame, "R Eye", (inset_x_r + 5, inset_y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (255, 255, 255), 1)
                except Exception:
                    pass

            # 6. Bottom Navigation Bar
            bar_y = h - 22
            nav_txt = "[R] Calibration/Sanity Mode   |   [S] 10-Min Session Mode   |   [Q] Quit"
            cv2.putText(frame, nav_txt, (20, bar_y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (180, 180, 180), 1)

            cv2.imshow("Sentinel Eye Detection (ConvNeXt-Tiny + MediaPipe)", frame)

            # ----------------------------------------------------------------
            # Keyboard Control Dispatcher
            # ----------------------------------------------------------------
            key = cv2.waitKey(1) & 0xFF

            if key == ord('q') or key == ord('Q') or key == 27:  # 'q' or ESC
                print("\n[Sentinel] User requested exit. Shutting down...")
                break

            # Key 'r' / 'R': Toggle Calibration/RGB Sanity Mode
            elif key == ord('r') or key == ord('R'):
                if sanity_state == "IDLE":
                    sanity_state = "WAIT_OPEN"
                    sanity_open_samples = []
                    sanity_close_samples = []
                    sanity_results = None
                    print("\n" + "=" * 75)
                    print("CALIBRATION / RGB SANITY MODE ACTIVATED (Press 'r' to cancel)")
                    print("Step 1: Keep eyes OPEN, look at camera, and press 'o' to capture 100 frames.")
                    print("=" * 75 + "\n", flush=True)
                else:
                    sanity_state = "IDLE"
                    print("\n[Sanity] Exited Calibration Mode. Resumed normal monitoring.\n", flush=True)

            # Key 'o' / 'O': Begin capturing 100 OPEN frames in Sanity Mode
            elif (key == ord('o') or key == ord('O')) and sanity_state == "WAIT_OPEN":
                sanity_state = "REC_OPEN"
                sanity_open_samples = []
                print("[Sanity] Capturing 100 OPEN frames... Keep eyes open!", flush=True)

            # Key 'c' / 'C': Begin capturing 100 CLOSED frames in Sanity Mode
            elif (key == ord('c') or key == ord('C')) and sanity_state == "WAIT_CLOSE":
                sanity_state = "REC_CLOSE"
                sanity_close_samples = []
                print("[Sanity] Capturing 100 CLOSED frames... Keep eyes closed!", flush=True)

            # Key 's' / 'S': Toggle 10-Minute Awake Session Mode
            elif key == ord('s') or key == ord('S'):
                if not session_active:
                    session_active = True
                    session_start_time = curr_time
                    session_alarm_count = 0
                    session_total_frames = 0
                    session_max_perclos = 0.0
                    session_longest_closure = 0.0
                    session_last_log_time = curr_time
                    session_summary = None
                    print("\n" + "=" * 75)
                    print("STARTING 10-MINUTE AWAKE SESSION BENCHMARK (600s)")
                    print(f"Work normally. Debounced alarms (PERCLOS > {PERCLOS_THRESHOLD_PCT:.0f}% or Continuous Closure >= {CONTINUOUS_CLOSURE_THRESHOLD_SEC:.1f}s) are tracked.")
                    print("Press 's' at any time to conclude early.")
                    print("=" * 75 + "\n", flush=True)
                else:
                    # User stopped session early
                    session_active = False
                    elapsed_session_sec = curr_time - session_start_time
                    session_summary = {
                        "duration_sec": elapsed_session_sec,
                        "total_frames": session_total_frames,
                        "alarm_count": session_alarm_count,
                        "max_perclos": session_max_perclos,
                        "longest_closure": session_longest_closure
                    }
                    print("\n" + "=" * 75)
                    print("10-MINUTE AWAKE SESSION CONCLUDED EARLY BY USER")
                    print("=" * 75)
                    print(f"Elapsed Time:          {elapsed_session_sec:.1f}s")
                    print(f"Frames Analyzed:       {session_total_frames:,}")
                    print(f"Debounced ALARM Count: {session_alarm_count}")
                    print(f"Max PERCLOS:           {session_max_perclos:.1f}%")
                    print("=" * 75 + "\n", flush=True)

    except KeyboardInterrupt:
        print("\n[Sentinel] Interrupted by user. Exiting...")
    finally:
        cap.release()
        face_mesh.close()
        cv2.destroyAllWindows()
        print("[Sentinel] Webcam and resources cleanly released.")


if __name__ == "__main__":
    main()
