"""
SENTINEL // Autonomous Driver Fatigue & Distraction Copilot
Ultra-Futuristic Chrome & Liquid-Metal Interface powered by PySide6.
Engineered with cognitive psychology & automotive safety standards:
- Polished chrome, glassmorphic obsidian, and specular neon lighting
- Biometric road vs. mirror gaze sector tape (Euro NCAP / NHTSA aligned)
- 1.8s Distraction Hazard Alert without false alarms during mirror checks
- 1.5s Micro-Sleep Emergency Alarm
- Liquid Chrome Neural Vigilance Core & AI Copilot Trip Guidance
"""

import sys
import os
import csv
import time
import math
from collections import deque
from typing import Optional, List, Tuple

import numpy as np

from PySide6.QtCore import Qt, QTimer, QRectF, QPointF, Signal, Slot, QSize, QLineF
from PySide6.QtGui import (
    QPainter, QColor, QPen, QBrush, QFont, QLinearGradient,
    QRadialGradient, QPolygonF, QImage, QPainterPath
)
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QStackedWidget, QSlider, QFrame,
    QGridLayout, QGraphicsDropShadowEffect, QSizePolicy, QCheckBox,
    QProgressBar, QComboBox
)

from sentinel_engine import TelemetrySnapshot, EyeMetric, SentinelPipelineWorker
from sentinel_i18n import (
    SUPPORTED_LANGUAGES, is_rtl, get_ui_font_family, get_mono_font_family,
    tr, translate_focus_state, translate_tier, translate_sector
)


# =====================================================================
# CHROME & CYBERNETIC COLOR PALETTE
# =====================================================================

BG_OBSIDIAN = "#05070D"
BG_CHROME_PANEL = "#090E17"
BG_CHROME_CARD = "#0E1524"
BORDER_DARK = "#1E2A3E"

# Specular Chrome & Liquid Metal Gradients
CHROME_WHITE    = QColor(255, 255, 255)
CHROME_PLATINUM = QColor(226, 232, 240)
CHROME_SILVER   = QColor(148, 163, 184)
CHROME_STEEL    = QColor(51, 65, 85)

# Luminous Cyber Signaling
COLOR_CYAN_GLOW = QColor(0, 242, 254)      # #00F2FE: Focused Safety / Hologram
COLOR_EMERALD   = QColor(16, 185, 129)     # #10B981: 100% Alert, Optimal
COLOR_AMBER     = QColor(245, 158, 11)     # #F59E0B: Mirror Glance / Caution
COLOR_CRIMSON   = QColor(255, 30, 86)      # #FF1E56: Emergency Hazard
COLOR_PURPLE    = QColor(168, 85, 247)     # #A855F7: Neural Core Accent


# =====================================================================
# 1. CHROME HOLOGRAPHIC CAMERA HUD (With Mirror vs Road Sector Tape)
# =====================================================================

class ChromeCameraHUDWidget(QWidget):
    """
    Cinematic Chrome HUD featuring:
    - Avionic Road vs. Mirror Gaze Tape at the top of the canvas
    - Specular chrome corner brackets and holographic reticles
    - Vertical laser biometric scanning beam
    - 3D Chrome Attitude Gyroscope
    - Multi-Hazard Emergency Strobe (Micro-sleep & Distraction)
    """
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(640, 420)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setStyleSheet(f"background: {BG_OBSIDIAN}; border: 1px solid #1E293B; border-radius: 12px;")
        
        self.current_frame: Optional[QImage] = None
        self.telemetry: TelemetrySnapshot = TelemetrySnapshot()
        self.lang: str = "en"
        self.font_family: str = "Segoe UI"
        self.laser_sweep_y = 0.0
        self.laser_dir = 1
        self.pulse_phase = 0.0

        self.anim_timer = QTimer(self)
        self.anim_timer.timeout.connect(self._on_anim_tick)
        self.anim_timer.start(25)

    def set_language(self, lang: str):
        self.lang = lang
        self.font_family = get_ui_font_family(lang)
        self.update()

    def update_frame(self, q_img: QImage, telemetry: TelemetrySnapshot):
        self.current_frame = q_img
        self.telemetry = telemetry
        self.update()

    def _on_anim_tick(self):
        self.laser_sweep_y += 3.5 * self.laser_dir
        h = max(self.height(), 100)
        if self.laser_sweep_y >= h - 10:
            self.laser_dir = -1
        elif self.laser_sweep_y <= 10:
            self.laser_dir = 1

        self.pulse_phase = (self.pulse_phase + 0.1) % (2 * math.pi)
        if self.telemetry.alert_level >= 2 or not self.current_frame:
            self.update()

    def paintEvent(self, event):
        painter = QPainter()
        if not painter.begin(self):
            return

        try:
            painter.setRenderHint(QPainter.Antialiasing)
            painter.setRenderHint(QPainter.TextAntialiasing)

            w, h = self.width(), self.height()
            painter.fillRect(0, 0, w, h, QColor(BG_OBSIDIAN))

            if self.current_frame and not self.current_frame.isNull():
                img_w = self.current_frame.width()
                img_h = self.current_frame.height()
                if img_w > 0 and img_h > 0:
                    scale = min(w / img_w, h / img_h)
                    draw_w = int(img_w * scale)
                    draw_h = int(img_h * scale)
                    off_x = (w - draw_w) // 2
                    off_y = (h - draw_h) // 2

                    painter.drawImage(QRectF(off_x, off_y, draw_w, draw_h), self.current_frame)

                    # 1. Top Gaze Tape (Road vs Mirrors)
                    self._draw_road_mirror_gaze_tape(painter, off_x, off_y, draw_w)

                    # 2. Sweeping Laser Biometric Beam
                    self._draw_laser_scan_beam(painter, off_x, off_y, draw_w, draw_h)

                    # 3. Chrome Holographic Eye Reticles
                    self._draw_chrome_reticles(painter, off_x, off_y, scale)

                    # 4. Chrome Attitude Gyroscope
                    self._draw_chrome_gyro(painter, w - 110, 48)
            else:
                self._draw_standby_visual(painter, w, h)

            # Polished Chrome Outer Framing
            self._draw_chrome_frame_brackets(painter, w, h)

            # Multi-Hazard Emergency Strobe Banner
            if self.telemetry.alert_level >= 2:
                self._draw_hazard_strobe_banner(painter, w, h)

        except Exception:
            pass
        finally:
            painter.end()

    def _draw_road_mirror_gaze_tape(self, p: QPainter, off_x: int, off_y: int, dw: int):
        """
        Renders an avionic horizontal sector tape with dual telemetry:
        1. Silver Triangle: 3D Head Orientation (▲ HEAD)
        2. Cyan/Crimson Diamond: Optical Eyeball Pupil Gaze (◆ EYE GAZE)
        """
        tape_w = min(480, dw - 40)
        tape_h = 28
        tape_x = off_x + (dw - tape_w) // 2
        tape_y = off_y + 12

        # Smoked obsidian-chrome capsule background
        tape_rect = QRectF(tape_x, tape_y, tape_w, tape_h)
        p.fillRect(tape_rect, QColor(9, 14, 23, 230))
        
        # Chrome border with specular metallic bevel
        p.setPen(QPen(QColor(148, 163, 184, 140), 1.2))
        p.drawRoundedRect(tape_rect, 14, 14)

        # Sector Labels
        p.setFont(QFont(self.font_family, 8 if is_rtl(self.lang) else 7, QFont.Bold))
        
        # Left Mirror sector
        is_l_mirror = (self.telemetry.head_yaw < -16 or self.telemetry.eye_gaze_h < -0.32)
        p.setPen(COLOR_AMBER if is_l_mirror else QColor(100, 116, 139))
        p.drawText(QRectF(tape_x + 8, tape_y + 4, 100, 20), Qt.AlignCenter, tr(self.lang, "hud_l_mirror"))

        # Road Center sector
        is_center = (abs(self.telemetry.head_yaw) <= 18 and abs(self.telemetry.eye_gaze_h) <= 0.30 and self.telemetry.eye_gaze_v <= 0.40)
        center_color = COLOR_EMERALD if is_center else QColor(100, 116, 139)
        p.setPen(center_color)
        p.drawText(QRectF(tape_x + (tape_w - 110) // 2, tape_y + 4, 110, 20), Qt.AlignCenter, tr(self.lang, "hud_road_ahead"))

        # Right Mirror sector
        is_r_mirror = (self.telemetry.head_yaw > 16 or self.telemetry.eye_gaze_h > 0.32)
        p.setPen(COLOR_AMBER if is_r_mirror else QColor(100, 116, 139))
        p.drawText(QRectF(tape_x + tape_w - 108, tape_y + 4, 100, 20), Qt.AlignCenter, tr(self.lang, "hud_r_mirror"))

        # 1. HEAD ORIENTATION BEACON (Silver Needle Triangle)
        norm_yaw = float(np.clip(self.telemetry.head_yaw / 45.0, -1.0, 1.0))
        head_x = tape_x + tape_w / 2 + norm_yaw * (tape_w / 2 - 24)
        p.setPen(QPen(CHROME_WHITE, 1.5))
        p.setBrush(QBrush(CHROME_PLATINUM))
        tri = QPolygonF([
            QPointF(head_x, tape_y + 3),
            QPointF(head_x - 4, tape_y + 9),
            QPointF(head_x + 4, tape_y + 9)
        ])
        p.drawPolygon(tri)

        # 2. EYEBALL PUPIL GAZE TARGET (Diamond Beacon with Halo)
        norm_gaze = float(np.clip(self.telemetry.eye_gaze_h, -1.0, 1.0))
        eye_x = tape_x + tape_w / 2 + norm_gaze * (tape_w / 2 - 24)

        if self.telemetry.is_distracted:
            eye_col = COLOR_CRIMSON
        elif "MIRROR" in self.telemetry.distraction_state or "MIRROR" in self.telemetry.eye_gaze_sector:
            eye_col = COLOR_AMBER
        else:
            eye_col = COLOR_CYAN_GLOW

        p.setPen(QPen(eye_col, 2))
        p.setBrush(QBrush(eye_col))
        diamond = QPolygonF([
            QPointF(eye_x, tape_y + tape_h - 11),
            QPointF(eye_x + 5, tape_y + tape_h - 6),
            QPointF(eye_x, tape_y + tape_h - 1),
            QPointF(eye_x - 5, tape_y + tape_h - 6)
        ])
        p.drawPolygon(diamond)

        # 3. Looking Down Warning Tag (e.g. Phone/Lap — synced with engine phone-glance detector)
        if self.telemetry.eye_gaze_sector == "LOOKING DOWN (PHONE)" or self.telemetry.distraction_state == "LOOKING DOWN (PHONE)":
            tag_w = 220 if is_rtl(self.lang) else 155
            tag_rect = QRectF(tape_x + (tape_w - tag_w) // 2, tape_y + tape_h + 4, tag_w, 20)
            p.fillRect(tag_rect, QColor(9, 14, 23, 220))
            tag_col = COLOR_CRIMSON if self.telemetry.distraction_duration >= 1.5 else COLOR_AMBER
            p.setPen(QPen(tag_col, 1))
            p.drawRoundedRect(tag_rect, 4, 4)
            p.setFont(QFont(self.font_family, 8 if is_rtl(self.lang) else 7, QFont.Bold))
            p.setPen(tag_col)
            p.drawText(tag_rect, Qt.AlignCenter, tr(self.lang, "hud_eyes_down"))

    def _draw_laser_scan_beam(self, p: QPainter, off_x: int, off_y: int, dw: int, dh: int):
        cur_y = off_y + (self.laser_sweep_y % dh)
        grad = QLinearGradient(off_x, cur_y - 14, off_x, cur_y + 14)
        grad.setColorAt(0.0, QColor(0, 242, 254, 0))
        grad.setColorAt(0.5, QColor(0, 242, 254, 45))
        grad.setColorAt(1.0, QColor(0, 242, 254, 0))
        p.fillRect(QRectF(off_x, cur_y - 14, dw, 28), QBrush(grad))

        p.setPen(QPen(QColor(0, 242, 254, 90), 1.5))
        p.drawLine(off_x, int(cur_y), off_x + dw, int(cur_y))

    def _draw_chrome_reticles(self, p: QPainter, off_x: int, off_y: int, scale: float):
        for eye, label in [(self.telemetry.left_eye, "L-EYE"), (self.telemetry.right_eye, "R-EYE")]:
            x1, y1, x2, y2 = eye.box
            if x2 <= x1 or y2 <= y1:
                continue

            rx1 = int(off_x + x1 * scale)
            ry1 = int(off_y + y1 * scale)
            rx2 = int(off_x + x2 * scale)
            ry2 = int(off_y + y2 * scale)
            rw = rx2 - rx1
            rh = ry2 - ry1
            cx = (rx1 + rx2) // 2
            cy = (ry1 + ry2) // 2
            radius = max(rw, rh) // 2 + 10

            is_drowsy = (eye.state == "DROWSY")
            color = COLOR_CRIMSON if is_drowsy else COLOR_CYAN_GLOW

            # 1. Specular Chrome Orbital Arcs
            p.setPen(QPen(QColor(color.red(), color.green(), color.blue(), 150), 2.0))
            p.setBrush(Qt.NoBrush)
            rot = int((self.pulse_phase * 35) % 360)
            p.drawArc(QRectF(cx - radius, cy - radius, radius * 2, radius * 2), rot * 16, 75 * 16)
            p.drawArc(QRectF(cx - radius, cy - radius, radius * 2, radius * 2), (rot + 180) * 16, 75 * 16)

            # 2. Chrome Beveled Corner Brackets
            c_len = max(8, int(rw * 0.30))
            p.setPen(QPen(color, 2.5))
            p.drawLine(rx1, ry1, rx1 + c_len, ry1)
            p.drawLine(rx1, ry1, rx1, ry1 + c_len)
            p.drawLine(rx2, ry1, rx2 - c_len, ry1)
            p.drawLine(rx2, ry1, rx2, ry1 + c_len)
            p.drawLine(rx1, ry2, rx1 + c_len, ry2)
            p.drawLine(rx1, ry2, rx1, ry2 - c_len)
            p.drawLine(rx2, ry2, rx2 - c_len, ry2)
            p.drawLine(rx2, ry2, rx2, ry2 - c_len)

            # 3. Pupil Laser Crosshair & Optical Gaze Vector
            px, py = eye.pupil
            if px > 0 and py > 0:
                rpx = int(off_x + px * scale)
                rpy = int(off_y + py * scale)
                p.setPen(QPen(color, 1.2, Qt.DashLine))
                p.drawEllipse(QPointF(rpx, rpy), 5, 5)
                p.drawLine(rpx - 8, rpy, rpx + 8, rpy)
                p.drawLine(rpx, rpy - 8, rpx, rpy + 8)

                # Dynamic Gaze Vector Arrow projecting from iris
                vx = int(eye.gaze_h * 20)
                vy = int(eye.gaze_v * 20)
                if abs(vx) > 3 or abs(vy) > 3:
                    vec_col = COLOR_CRIMSON if eye.gaze_v > 0.42 else (COLOR_AMBER if abs(eye.gaze_h) > 0.32 else COLOR_CYAN_GLOW)
                    p.setPen(QPen(vec_col, 2.0))
                    p.drawLine(rpx, rpy, rpx + vx, rpy + vy)
                    p.setBrush(QBrush(vec_col))
                    p.drawEllipse(QPointF(rpx + vx, rpy + vy), 2, 2)

            # 4. Floating Chrome Pill Badge (Openness + Eye Gaze Sector)
            badge_w = max(rw + 34, 110)
            badge_rect = QRectF(cx - badge_w / 2, ry2 + 6, badge_w, 20)
            p.fillRect(badge_rect, QColor(9, 14, 23, 220))
            p.setPen(QPen(QColor(148, 163, 184, 100), 1))
            p.drawRoundedRect(badge_rect, 4, 4)

            p.setFont(QFont(self.font_family, 8 if is_rtl(self.lang) else 7, QFont.Bold))
            p.setPen(color)
            side_lbl = tr(self.lang, "side_l") if label.upper().startswith("L") else tr(self.lang, "side_r")
            if is_drowsy:
                txt = tr(self.lang, "hud_eye_closed_tag", side=side_lbl)
            else:
                sector_short = translate_sector(self.lang, eye.gaze_sector)
                txt = tr(self.lang, "hud_eye_open_tag", side=side_lbl, pct=eye.aperture_pct, sector=sector_short)
            p.drawText(badge_rect, Qt.AlignCenter, txt)

    def _draw_chrome_gyro(self, p: QPainter, cx: int, cy: int):
        radius = 32
        p.save()
        try:
            p.translate(cx + radius, cy + radius)
            
            # Polished chrome gimbal casing
            p.setPen(QPen(QColor(148, 163, 184, 180), 1.5))
            p.setBrush(QBrush(QColor(9, 14, 23, 210)))
            p.drawEllipse(QPointF(0, 0), radius, radius)

            # Horizon & crosshairs
            p.setPen(QPen(QColor(100, 116, 139, 90), 1, Qt.DotLine))
            p.drawLine(-radius + 4, 0, radius - 4, 0)
            p.drawLine(0, -radius + 4, 0, radius - 4)

            yaw = 0.0 if math.isnan(self.telemetry.head_yaw) else self.telemetry.head_yaw
            pitch = 0.0 if math.isnan(self.telemetry.head_pitch) else self.telemetry.head_pitch
            max_off = float(radius - 8)
            yo = float(np.clip(yaw / 40.0 * max_off, -max_off, max_off))
            po = float(np.clip(pitch / 40.0 * max_off, -max_off, max_off))

            dot_col = COLOR_CRIMSON if self.telemetry.is_distracted else (COLOR_AMBER if self.telemetry.distraction_state == "MIRROR CHECK" else COLOR_CYAN_GLOW)
            p.setPen(QPen(dot_col, 2))
            p.setBrush(QBrush(dot_col))
            p.drawEllipse(QPointF(yo, po), 4, 4)

            p.setFont(QFont(self.font_family, 8 if is_rtl(self.lang) else 7, QFont.Bold))
            p.setPen(CHROME_SILVER)
            p.drawText(QRectF(-40, radius + 3, 80, 16), Qt.AlignCenter, tr(self.lang, "hud_head_gyro"))
        finally:
            p.restore()

    def _draw_chrome_frame_brackets(self, p: QPainter, w: int, h: int):
        # Top-left and bottom-right metallic brackets
        p.setPen(QPen(COLOR_CYAN_GLOW, 1.8))
        p.setBrush(Qt.NoBrush)
        bl = 24
        p.drawLine(10, 10, 10 + bl, 10)
        p.drawLine(10, 10, 10, 10 + bl)
        p.drawLine(w - 10, 10, w - 10 - bl, 10)
        p.drawLine(w - 10, 10, w - 10, 10 + bl)
        p.drawLine(10, h - 10, 10 + bl, h - 10)
        p.drawLine(10, h - 10, 10, h - 10 - bl)
        p.drawLine(w - 10, h - 10, w - 10 - bl, h - 10)
        p.drawLine(w - 10, h - 10, w - 10, h - 10 - bl)

        p.setFont(QFont(self.font_family, 9 if is_rtl(self.lang) else 8, QFont.Bold))
        p.setPen(CHROME_PLATINUM)
        align = (Qt.AlignAbsolute | Qt.AlignRight | Qt.AlignVCenter) if is_rtl(self.lang) else (Qt.AlignAbsolute | Qt.AlignLeft | Qt.AlignVCenter)
        p.drawText(QRectF(20, h - 30, w - 40, 20), align, tr(self.lang, "hud_active_bar"))

    def _draw_hazard_strobe_banner(self, p: QPainter, w: int, h: int):
        banner_h = 58
        by = 46
        banner_rect = QRectF(0, by, w, banner_h)
        
        flash_alpha = int(195 + 60 * math.sin(self.pulse_phase * 4))
        
        if self.telemetry.alert_reason == "FACE_LOST_WHILE_DROWSY":
            bg_col = QColor(255, 30, 86, flash_alpha)
            main_msg = tr(self.lang, "hud_banner_face_lost_main")
            sub_msg = tr(self.lang, "hud_banner_face_lost_sub")
        elif self.telemetry.alert_reason == "EYE_DISTRACTION" or "EYE GAZE" in self.telemetry.distraction_state:
            bg_col = QColor(255, 30, 86, flash_alpha)
            main_msg = tr(self.lang, "hud_banner_eye_dist_main", dur=self.telemetry.distraction_duration)
            sub_msg = tr(self.lang, "hud_banner_eye_dist_sub")
        elif self.telemetry.alert_reason == "DISTRACTION":
            bg_col = QColor(255, 30, 86, flash_alpha)
            main_msg = tr(self.lang, "hud_banner_head_dist_main", dur=self.telemetry.distraction_duration)
            sub_msg = tr(self.lang, "hud_banner_head_dist_sub")
        elif self.telemetry.alert_reason == "MICROSLEEP":
            bg_col = QColor(255, 30, 86, flash_alpha)
            main_msg = tr(self.lang, "hud_banner_microsleep_main", dur=self.telemetry.closure_duration)
            sub_msg = tr(self.lang, "hud_banner_microsleep_sub")
        elif self.telemetry.alert_reason == "FATIGUE":
            bg_col = QColor(255, 30, 86, flash_alpha)
            main_msg = tr(self.lang, "hud_banner_fatigue_main", score=self.telemetry.composite_fatigue_score)
            sub_msg = tr(self.lang, "hud_banner_fatigue_sub")
        elif self.telemetry.alert_reason == "COFFEE_ADVISORY" or self.telemetry.is_yawning:
            bg_col = QColor(245, 158, 11, flash_alpha)
            main_msg = tr(self.lang, "hud_banner_coffee_main")
            sub_msg = tr(self.lang, "hud_banner_coffee_sub")
        else:
            bg_col = QColor(245, 158, 11, flash_alpha)
            main_msg = tr(self.lang, "hud_banner_warn_main")
            sub_msg = tr(self.lang, "hud_banner_warn_sub")

        p.fillRect(banner_rect, bg_col)

        # Warning Stripes
        p.setPen(QPen(QColor(0, 0, 0, 65), 3))
        for sx in range(0, w + banner_h, 24):
            p.drawLine(sx, by, sx - banner_h, by + banner_h)

        p.setFont(QFont(self.font_family, 13, QFont.Bold))
        p.setPen(Qt.white)
        p.drawText(QRectF(0, by + 6, w, 24), Qt.AlignCenter, main_msg)

        p.setFont(QFont(self.font_family, 9, QFont.Bold))
        p.drawText(QRectF(0, by + 32, w, 20), Qt.AlignCenter, sub_msg)

    def _draw_standby_visual(self, p: QPainter, w: int, h: int):
        p.setFont(QFont(self.font_family, 12, QFont.Bold))
        p.setPen(COLOR_CYAN_GLOW)
        p.drawText(QRectF(0, h // 2 - 30, w, 30), Qt.AlignCenter, tr(self.lang, "hud_init_title"))
        p.setFont(QFont(self.font_family, 10))
        p.setPen(CHROME_SILVER)
        p.drawText(QRectF(0, h // 2 + 4, w, 30), Qt.AlignCenter, tr(self.lang, "hud_init_sub"))


# =====================================================================
# 2. LIQUID CHROME VIGILANCE CORE (Polished Metallic Reactor)
# =====================================================================

class ChromeVigilanceCoreWidget(QWidget):
    """
    Polished double-bezel chrome reactor dial showing overall alertness (0-100%).
    """
    def __init__(self, parent=None):
        super().__init__(parent)
        self.alertness_pct = 100
        self.lang = "en"
        self.font_family = "Segoe UI"
        self._status_key = "vig_optimal"
        self.status_title = tr("en", "vig_optimal")
        self.setMinimumSize(175, 175)

    def set_language(self, lang: str):
        self.lang = lang
        self.font_family = get_ui_font_family(lang)
        self.status_title = tr(lang, self._status_key)
        self.update()

    def set_alertness(self, score_0_to_1: float, alert_level: int, reason: str):
        self.alertness_pct = int(np.clip((1.0 - score_0_to_1) * 100, 0, 100))
        if alert_level == 3:
            self._status_key = "vig_distracted" if reason in ("DISTRACTION", "EYE_DISTRACTION") else "vig_critical"
        elif alert_level == 2:
            self._status_key = "vig_warning"
        elif self.alertness_pct < 65:
            self._status_key = "vig_fatigued"
        elif self.alertness_pct < 85:
            self._status_key = "vig_attentive"
        else:
            self._status_key = "vig_optimal"
        self.status_title = tr(self.lang, self._status_key)
        self.update()

    def paintEvent(self, event):
        p = QPainter()
        if not p.begin(self):
            return
        try:
            p.setRenderHint(QPainter.Antialiasing)
            w, h = self.width(), self.height()
            side = min(w, h) - 22
            cx, cy = w / 2, h / 2 - 4
            rect = QRectF(cx - side / 2, cy - side / 2, side, side)

            if self.alertness_pct >= 75:
                accent_color = COLOR_EMERALD
            elif self.alertness_pct >= 45:
                accent_color = COLOR_AMBER
            else:
                accent_color = COLOR_CRIMSON

            # Polished Chrome Outer Bezel (Linear Metallic Gradient)
            grad_bezel = QLinearGradient(0, 0, w, h)
            grad_bezel.setColorAt(0.0, QColor(226, 232, 240, 180))
            grad_bezel.setColorAt(0.5, QColor(51, 65, 85, 220))
            grad_bezel.setColorAt(1.0, QColor(148, 163, 184, 180))
            p.setPen(QPen(QBrush(grad_bezel), 11, Qt.SolidLine, Qt.RoundCap))
            p.drawArc(rect, int(-220 * 16), int(-260 * 16))

            # Dynamic Energy Arc
            span = int(-260 * (self.alertness_pct / 100.0) * 16)
            p.setPen(QPen(accent_color, 7, Qt.SolidLine, Qt.RoundCap))
            p.drawArc(rect, int(-220 * 16), span)

            # Center Numerical Readout with Specular Chrome Highlight
            p.setFont(QFont(self.font_family, 27, QFont.Bold))
            p.setPen(CHROME_WHITE)
            p.drawText(QRectF(cx - side / 2, cy - 26, side, 34), Qt.AlignCenter, f"{self.alertness_pct}%")

            # Status Subtitle
            p.setFont(QFont(self.font_family, 10 if is_rtl(self.lang) else 9, QFont.Bold))
            p.setPen(accent_color)
            p.drawText(QRectF(cx - side / 2, cy + 12, side, 20), Qt.AlignCenter, self.status_title)

            # Bottom Chrome Tag
            p.setFont(QFont(self.font_family, 8 if is_rtl(self.lang) else 7, QFont.Bold))
            p.setPen(CHROME_SILVER)
            p.drawText(QRectF(0, h - 16, w, 16), Qt.AlignCenter, tr(self.lang, "vig_caption"))
        finally:
            p.end()


# =====================================================================
# 3. CHROME ROAD FOCUS & GAZE MONITOR
# =====================================================================

class ChromeGazeFocusWidget(QWidget):
    """
    Displays current Driver Multi-Modal Attention State with an integrated
    2D Eye Gaze Radar Crosshair (mirrors automatically in RTL layouts).
    """
    def __init__(self, parent=None):
        super().__init__(parent)
        self.lang = "en"
        self.font_family = "Segoe UI"
        self.state = "FORWARD ROAD"
        self.duration = 0.0
        self.yaw = 0.0
        self.gaze_h = 0.0
        self.gaze_v = 0.0
        self.sector = "FORWARD ROAD"
        self.setMinimumHeight(78)

    def set_language(self, lang: str):
        self.lang = lang
        self.font_family = get_ui_font_family(lang)
        self.update()

    def set_gaze(self, state: str, dur: float, yaw: float, gaze_h: float = 0.0, gaze_v: float = 0.0, sector: str = "FORWARD ROAD"):
        self.state = state
        self.duration = dur
        self.yaw = yaw
        self.gaze_h = gaze_h
        self.gaze_v = gaze_v
        self.sector = sector
        self.update()

    def paintEvent(self, event):
        p = QPainter()
        if not p.begin(self):
            return
        try:
            p.setRenderHint(QPainter.Antialiasing)
            w, h = self.width(), self.height()
            rtl = is_rtl(self.lang)
            
            # Obsidian metallic card
            p.fillRect(0, 0, w, h, QColor(BG_CHROME_CARD))
            p.setPen(QPen(QColor(BORDER_DARK), 1))
            p.drawRoundedRect(0, 0, w - 1, h - 1, 6, 6)

            sector_loc = translate_sector(self.lang, self.sector)
            if "EYE GAZE" in self.state:
                status_col = COLOR_CRIMSON
                status_txt = tr(self.lang, "gaze_dist_eye_title", dur=self.duration)
                desc_txt = tr(self.lang, "gaze_dist_eye_desc", sector=sector_loc)
            elif "DISTRACT" in self.state:
                status_col = COLOR_CRIMSON
                status_txt = tr(self.lang, "gaze_dist_head_title", dur=self.duration)
                desc_txt = tr(self.lang, "gaze_dist_head_desc")
            elif self.state == "MIRROR CHECK":
                status_col = COLOR_AMBER
                status_txt = tr(self.lang, "gaze_mirror_title", dur=self.duration)
                desc_txt = tr(self.lang, "gaze_mirror_desc")
            elif self.state == "LOOKING DOWN (PHONE)" or self.sector == "LOOKING DOWN (PHONE)":
                status_col = COLOR_AMBER
                status_txt = tr(self.lang, "gaze_down_title")
                desc_txt = tr(self.lang, "gaze_down_desc")
            else:
                status_col = COLOR_EMERALD
                status_txt = tr(self.lang, "gaze_forward_title")
                desc_txt = tr(self.lang, "gaze_forward_desc")

            # Mini 2D Eye Gaze Radar Crosshair (Left in RTL, Right in LTR)
            radar_s = 34
            rx = 10 if rtl else (w - radar_s - 10)
            ry = 12
            text_x = (rx + radar_s + 8) if rtl else 10
            text_w = w - radar_s - 28
            text_align = (Qt.AlignAbsolute | Qt.AlignRight | Qt.AlignVCenter) if rtl else (Qt.AlignAbsolute | Qt.AlignLeft | Qt.AlignVCenter)

            p.setFont(QFont(self.font_family, 9 if rtl else 10, QFont.Bold))
            p.setPen(status_col)
            p.drawText(QRectF(text_x, 8, text_w, 20), text_align, status_txt)

            p.setFont(QFont(self.font_family, 8))
            p.setPen(CHROME_SILVER)
            p.drawText(QRectF(text_x, 29, text_w, 18), text_align, desc_txt)

            p.setPen(QPen(QColor(51, 65, 85), 1))
            p.setBrush(QBrush(QColor(9, 14, 23)))
            p.drawRoundedRect(rx, ry, radar_s, radar_s, 4, 4)
            p.setPen(QPen(QColor(100, 116, 139, 90), 1, Qt.DotLine))
            p.drawLine(rx + radar_s // 2, ry, rx + radar_s // 2, ry + radar_s)
            p.drawLine(rx, ry + radar_s // 2, rx + radar_s, ry + radar_s // 2)

            # Pupil Gaze Target Dot
            dot_x = rx + radar_s // 2 + int(self.gaze_h * (radar_s // 2 - 3))
            dot_y = ry + radar_s // 2 + int(self.gaze_v * (radar_s // 2 - 3))
            p.setPen(QPen(status_col, 2))
            p.setBrush(QBrush(status_col))
            p.drawEllipse(QPointF(dot_x, dot_y), 3, 3)

            # Progress bar towards 1.8s limit (grows right-to-left in RTL)
            bar_w = w - 24
            p.fillRect(12, 58, bar_w, 4, QColor(30, 41, 59))
            if self.duration > 0:
                prog_w = int(min(self.duration / 1.80, 1.0) * bar_w)
                px = (12 + bar_w - prog_w) if rtl else 12
                p.fillRect(px, 58, prog_w, 4, status_col)
        finally:
            p.end()


# =====================================================================
# 4. CHROME 2.0s EMERGENCY TIMER
# =====================================================================

class ChromeEmergencyTimerWidget(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.lang = "en"
        self.font_family = "Segoe UI"
        self.duration = 0.0
        self.threshold_sec = 2.00
        self.is_closed = False
        self.setMinimumSize(140, 115)

    def set_threshold(self, threshold_sec: float):
        self.threshold_sec = max(0.50, float(threshold_sec))
        self.update()

    def set_language(self, lang: str):
        self.lang = lang
        self.font_family = get_ui_font_family(lang)
        self.update()

    def set_duration(self, seconds: float, is_closed: bool):
        self.duration = seconds
        self.is_closed = is_closed
        self.update()

    def paintEvent(self, event):
        p = QPainter()
        if not p.begin(self):
            return
        try:
            p.setRenderHint(QPainter.Antialiasing)
            w, h = self.width(), self.height()
            radius = min(w, h) / 2 - 14
            cx, cy = w / 2, h / 2 - 8
            rect = QRectF(cx - radius, cy - radius, radius * 2, radius * 2)

            # Base Chrome ring
            p.setPen(QPen(QColor(30, 41, 59), 6))
            p.drawEllipse(QPointF(cx, cy), radius, radius)

            # Emergency Countdown Arc
            norm_val = min(self.duration / self.threshold_sec, 1.0)
            span_angle = int(-360 * norm_val * 16)
            sweep_col = COLOR_CRIMSON if self.duration >= self.threshold_sec else (COLOR_AMBER if self.duration >= 0.55 else COLOR_EMERALD)
            p.setPen(QPen(sweep_col, 6, Qt.SolidLine, Qt.RoundCap))
            p.drawArc(rect, 90 * 16, span_angle)

            # Numerical Seconds
            p.setFont(QFont("Consolas", 15, QFont.Bold))
            p.setPen(COLOR_CRIMSON if self.duration >= self.threshold_sec else CHROME_WHITE)
            p.drawText(QRectF(cx - radius, cy - 14, radius * 2, 28), Qt.AlignCenter, f"{self.duration:.2f}s")

            p.setFont(QFont(self.font_family, 8 if is_rtl(self.lang) else 7, QFont.Bold))
            p.setPen(CHROME_SILVER)
            cap = tr(self.lang, "timer_active") if self.is_closed else tr(self.lang, "timer_idle")
            p.drawText(QRectF(0, h - 16, w, 16), Qt.AlignCenter, cap)
        finally:
            p.end()


# =====================================================================
# 5. CHROME VITAL RHYTHM WAVEFORM (Specular Silver Ribbon)
# =====================================================================

class ChromeVitalWaveformWidget(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.lang = "en"
        self.font_family = "Segoe UI"
        self.history = deque(maxlen=180)
        self.setMinimumHeight(65)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

    def set_language(self, lang: str):
        self.lang = lang
        self.font_family = get_ui_font_family(lang)
        self.update()

    def add_sample(self, fatigue_val: float):
        self.history.append(fatigue_val)
        self.update()

    def paintEvent(self, event):
        p = QPainter()
        if not p.begin(self):
            return
        try:
            p.setRenderHint(QPainter.Antialiasing)
            w, h = self.width(), self.height()

            # Obsidian metallic background
            p.fillRect(0, 0, w, h, QColor(BG_CHROME_CARD))
            p.setPen(QPen(QColor(BORDER_DARK), 1))
            p.drawRoundedRect(0, 0, w - 1, h - 1, 6, 6)

            # Ambient grid
            p.setPen(QPen(QColor(255, 255, 255, 10), 1, Qt.DotLine))
            for gx in range(0, w, 45):
                p.drawLine(gx, 0, gx, h)
            p.drawLine(0, int(h * 0.5), w, int(h * 0.5))

            # Amber Risk Ceiling (50%)
            thresh_y = int(h * (1.0 - 0.50))
            p.setPen(QPen(QColor(245, 158, 11, 90), 1, Qt.DashLine))
            p.drawLine(0, thresh_y, w, thresh_y)
            p.setFont(QFont(self.font_family, 8 if is_rtl(self.lang) else 7, QFont.Bold))
            p.setPen(QColor(245, 158, 11, 160))
            align = (Qt.AlignAbsolute | Qt.AlignRight | Qt.AlignBottom) if is_rtl(self.lang) else (Qt.AlignAbsolute | Qt.AlignLeft | Qt.AlignBottom)
            p.drawText(QRectF(8, thresh_y - 16, w - 16, 15), align, tr(self.lang, "wave_thresh"))

            if len(self.history) < 2:
                return

            pts = []
            step = w / max(len(self.history) - 1, 1)
            for i, val in enumerate(self.history):
                px = i * step
                py = h - 6 - val * (h - 12)
                pts.append(QPointF(px, py))

            # Filled Chrome/Cyan gradient ribbon
            path = QPainterPath()
            path.moveTo(0, h)
            for pt in pts:
                path.lineTo(pt)
            path.lineTo(w, h)
            path.closeSubpath()

            grad = QLinearGradient(0, 0, 0, h)
            grad.setColorAt(0.0, QColor(0, 242, 254, 75))
            grad.setColorAt(1.0, QColor(0, 242, 254, 0))
            p.fillPath(path, QBrush(grad))

            # Specular crest line
            p.setPen(QPen(CHROME_WHITE, 2.0))
            for i in range(len(pts) - 1):
                p.drawLine(pts[i], pts[i + 1])
        finally:
            p.end()


# =====================================================================
# MAIN WINDOW: SENTINEL CHROME EDITION
# =====================================================================

class SentinelMainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("SENTINEL // Cyber-Avionics Driver Copilot")
        self.resize(1380, 860)
        self.setStyleSheet(f"""
            QMainWindow {{ background: {BG_OBSIDIAN}; }}
            QWidget {{ color: #F1F5F9; font-family: 'Segoe UI', sans-serif; }}
            QLabel {{ font-size: 11px; }}
            QFrame {{ border: none; }}
        """)

        self.lang = "en"
        self.telemetry_history = deque(maxlen=18000)  # Bounded ~1 hr @ 5 Hz (fixes unbounded RAM growth)
        self._last_log_time: float = 0.0

        self.worker = SentinelPipelineWorker()
        self.worker.frame_ready.connect(self.on_frame_received)
        self.worker.error_signal.connect(self.on_worker_error)

        self._init_layout()
        self.apply_language("en")
        self.worker.start()

    def closeEvent(self, event):
        self.worker.stop()
        event.accept()

    def _init_layout(self):
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_vbox = QVBoxLayout(central_widget)
        main_vbox.setContentsMargins(14, 12, 14, 12)
        main_vbox.setSpacing(10)

        main_vbox.addWidget(self._build_top_bar())

        workspace_hbox = QHBoxLayout()
        workspace_hbox.setSpacing(12)

        workspace_hbox.addWidget(self._build_left_rail())

        self.center_stack = QStackedWidget()
        self.camera_hud = ChromeCameraHUDWidget()
        self.center_stack.addWidget(self.camera_hud)                         # 0: Live HUD
        self.center_stack.addWidget(self._build_trip_safety_page())          # 1: Trip Safety
        self.center_stack.addWidget(self._build_ai_brain_page())             # 2: AI Brain
        self.center_stack.addWidget(self._build_settings_page())             # 3: Preferences
        workspace_hbox.addWidget(self.center_stack, stretch=7)

        workspace_hbox.addWidget(self._build_right_panel(), stretch=3)

        main_vbox.addLayout(workspace_hbox, stretch=1)
        main_vbox.addWidget(self._build_bottom_strip())

    def _build_top_bar(self) -> QWidget:
        bar = QFrame()
        bar.setStyleSheet(f"""
            QFrame {{
                background: {BG_CHROME_PANEL};
                border: 1px solid {BORDER_DARK};
                border-radius: 8px;
                padding: 4px;
            }}
        """)
        hbox = QHBoxLayout(bar)
        hbox.setContentsMargins(16, 6, 16, 6)

        title_box = QVBoxLayout()
        brand_row = QHBoxLayout()
        logo_icon = QLabel("🛡")
        logo_icon.setStyleSheet("font-size: 16px; margin-right: 4px;")
        brand_row.addWidget(logo_icon)

        self.title_lbl = QLabel("SENTINEL // CHROME COPILOT")
        self.title_lbl.setStyleSheet(f"font-size: 15px; font-weight: bold; letter-spacing: 2px; color: {CHROME_WHITE.name()};")
        brand_row.addWidget(self.title_lbl)
        brand_row.addStretch()
        title_box.addLayout(brand_row)

        self.sub_lbl = QLabel("BIO-SENSORY DRIVER SHIELD // 2.0S MICRO-SLEEP & 1.8S DISTRACTION SENSOR")
        self.sub_lbl.setStyleSheet("font-size: 8px; color: #64748B; letter-spacing: 1.5px;")
        title_box.addWidget(self.sub_lbl)
        hbox.addLayout(title_box)

        hbox.addStretch()

        self.shield_status_lbl = QLabel("● SHIELD: ACTIVE & WATCHING")
        self.shield_status_lbl.setStyleSheet("background: rgba(16, 185, 129, 0.15); border: 1px solid #10B981; border-radius: 14px; padding: 5px 14px; font-size: 10px; font-weight: bold; color: #34D399;")
        hbox.addWidget(self.shield_status_lbl)

        self.cam_pill = QLabel("CAMERA: 1080P REAL-TIME")
        self.cam_pill.setStyleSheet("background: #0E1524; border: 1px solid #1E293B; border-radius: 14px; padding: 5px 12px; font-size: 10px; font-weight: bold; color: #94A3B8;")
        hbox.addWidget(self.cam_pill)

        self.gpu_pill = QLabel("GPU: RTX 5060 [TENSOR CORES]")
        self.gpu_pill.setStyleSheet("background: rgba(168, 85, 247, 0.15); border: 1px solid #A855F7; border-radius: 14px; padding: 5px 12px; font-size: 10px; font-weight: bold; color: #C084FC;")
        hbox.addWidget(self.gpu_pill)

        self.fps_lbl = QLabel("FPS: --")
        self.fps_lbl.setStyleSheet("background: #0E1524; border: 1px solid #1E293B; border-radius: 14px; padding: 5px 12px; font-size: 10px; font-weight: bold; color: #38BDF8;")
        hbox.addWidget(self.fps_lbl)

        # Language Selector (English / Arabic RTL / Kurdish Sorani RTL)
        self.lang_combo = QComboBox()
        for code, display_name in SUPPORTED_LANGUAGES:
            self.lang_combo.addItem(display_name, code)
        self.lang_combo.setMinimumWidth(128)
        self.lang_combo.setStyleSheet("""
            QComboBox {
                background: #0E1524;
                border: 1px solid #00F2FE;
                border-radius: 14px;
                padding: 4px 12px;
                font-size: 10px;
                font-weight: bold;
                color: #F8FAFC;
            }
            QComboBox::drop-down {
                border: none;
                width: 18px;
            }
            QComboBox QAbstractItemView {
                background: #0E1524;
                border: 1px solid #334155;
                color: #F8FAFC;
                selection-background-color: #00F2FE;
                selection-color: #05070D;
            }
        """)
        self.lang_combo.currentIndexChanged.connect(
            lambda idx: self.apply_language(self.lang_combo.itemData(idx))
        )
        hbox.addWidget(self.lang_combo)

        return bar

    def _build_left_rail(self) -> QWidget:
        self.left_rail = QFrame()
        self.left_rail.setFixedWidth(182)
        vbox = QVBoxLayout(self.left_rail)
        vbox.setContentsMargins(10, 14, 10, 14)
        vbox.setSpacing(8)

        self.dock_lbl = QLabel("NAVIGATION DOCK")
        self.dock_lbl.setStyleSheet("font-size: 8px; font-weight: bold; letter-spacing: 1.5px; color: #475569; margin-bottom: 4px;")
        vbox.addWidget(self.dock_lbl)

        self.btn_nav_hud = QPushButton("👁 LIVE COPILOT")
        self.btn_nav_hud.setCheckable(True)
        self.btn_nav_hud.setChecked(True)
        self.btn_nav_hud.clicked.connect(lambda: self._switch_tab(0, self.btn_nav_hud))
        vbox.addWidget(self.btn_nav_hud)

        self.btn_nav_analytics = QPushButton("📊 TRIP METRICS")
        self.btn_nav_analytics.setCheckable(True)
        self.btn_nav_analytics.clicked.connect(lambda: self._switch_tab(1, self.btn_nav_analytics))
        vbox.addWidget(self.btn_nav_analytics)

        self.btn_nav_model = QPushButton("🧠 AI NEURAL BRAIN")
        self.btn_nav_model.setCheckable(True)
        self.btn_nav_model.clicked.connect(lambda: self._switch_tab(2, self.btn_nav_model))
        vbox.addWidget(self.btn_nav_model)

        self.btn_nav_settings = QPushButton("⚙ PREFERENCES")
        self.btn_nav_settings.setCheckable(True)
        self.btn_nav_settings.clicked.connect(lambda: self._switch_tab(3, self.btn_nav_settings))
        vbox.addWidget(self.btn_nav_settings)

        vbox.addStretch()

        self.tools_lbl = QLabel("DIAGNOSTIC CONTROLS")
        self.tools_lbl.setStyleSheet("font-size: 8px; font-weight: bold; letter-spacing: 1.5px; color: #475569; margin-bottom: 2px;")
        vbox.addWidget(self.tools_lbl)

        self.btn_calib = QPushButton("🎯 CALIBRATE GAZE")
        self.btn_calib.clicked.connect(self._on_calibrate_clicked)
        vbox.addWidget(self.btn_calib)

        self.btn_test_audio = QPushButton("🔊 TEST ALARM")
        self.btn_test_audio.clicked.connect(self.worker.test_audio)
        vbox.addWidget(self.btn_test_audio)

        self.mute_check = QCheckBox("MUTE AUDIO")
        self.mute_check.setStyleSheet("font-size: 9px; font-weight: bold; color: #94A3B8; padding: 4px;")
        self.mute_check.toggled.connect(lambda val: self.worker.set_muted(val))
        vbox.addWidget(self.mute_check)

        return self.left_rail

    def _on_calibrate_clicked(self):
        self.worker.calibrate_gaze()
        self.shield_status_lbl.setText(tr(self.lang, "btn_calib_done"))
        self._set_style_cached(self.shield_status_lbl, "_last_shield_style", "background: rgba(0, 242, 254, 0.25); border: 1px solid #00F2FE; border-radius: 14px; padding: 5px 14px; font-size: 10px; font-weight: bold; color: #00F2FE;")

    def _switch_tab(self, index: int, active_btn: QPushButton):
        self.center_stack.setCurrentIndex(index)
        for btn in [self.btn_nav_hud, self.btn_nav_analytics, self.btn_nav_model, self.btn_nav_settings]:
            btn.setChecked(btn == active_btn)

    def _build_right_panel(self) -> QWidget:
        panel = QFrame()
        panel.setStyleSheet(f"""
            QFrame {{
                background: {BG_CHROME_PANEL};
                border: 1px solid {BORDER_DARK};
                border-radius: 8px;
            }}
        """)
        vbox = QVBoxLayout(panel)
        vbox.setContentsMargins(14, 14, 14, 14)
        vbox.setSpacing(10)

        # 1. Liquid Chrome Vigilance Core
        self.sec_hdr_vigilance = self._make_section_header("NEURAL VIGILANCE CORE")
        vbox.addWidget(self.sec_hdr_vigilance)
        self.vigilance_core = ChromeVigilanceCoreWidget()
        vbox.addWidget(self.vigilance_core, alignment=Qt.AlignCenter)

        # 2. Road Focus & Mirror Awareness Sensor
        self.sec_hdr_gaze = self._make_section_header("GAZE & MIRROR AWARENESS")
        vbox.addWidget(self.sec_hdr_gaze)
        self.gaze_widget = ChromeGazeFocusWidget()
        vbox.addWidget(self.gaze_widget)

        # 3. Dual Eye Scanner Bars
        self.sec_hdr_aperture = self._make_section_header("OPTICAL APERTURE")
        vbox.addWidget(self.sec_hdr_aperture)
        eyes_card = QFrame()
        eyes_card.setStyleSheet("background: #0E1524; border: 1px solid #1E293B; border-radius: 6px; padding: 6px;")
        eyes_layout = QVBoxLayout(eyes_card)
        eyes_layout.setSpacing(6)

        # Left Eye
        l_row = QHBoxLayout()
        self.lbl_left_eye_title = QLabel("LEFT EYE:")
        l_row.addWidget(self.lbl_left_eye_title)
        l_row.addStretch()
        self.lbl_l_state = QLabel("100% OPEN")
        self.lbl_l_state.setStyleSheet("font-weight: bold; color: #34D399; font-size: 11px;")
        l_row.addWidget(self.lbl_l_state)
        eyes_layout.addLayout(l_row)

        self.bar_left_eye = QProgressBar()
        self.bar_left_eye.setRange(0, 100)
        self.bar_left_eye.setValue(100)
        self.bar_left_eye.setTextVisible(False)
        self.bar_left_eye.setFixedHeight(5)
        self.bar_left_eye.setStyleSheet("QProgressBar { background: #1E293B; border-radius: 2px; } QProgressBar::chunk { background: #00F2FE; border-radius: 2px; }")
        eyes_layout.addWidget(self.bar_left_eye)

        # Right Eye
        r_row = QHBoxLayout()
        self.lbl_right_eye_title = QLabel("RIGHT EYE:")
        r_row.addWidget(self.lbl_right_eye_title)
        r_row.addStretch()
        self.lbl_r_state = QLabel("100% OPEN")
        self.lbl_r_state.setStyleSheet("font-weight: bold; color: #34D399; font-size: 11px;")
        r_row.addWidget(self.lbl_r_state)
        eyes_layout.addLayout(r_row)

        self.bar_right_eye = QProgressBar()
        self.bar_right_eye.setRange(0, 100)
        self.bar_right_eye.setValue(100)
        self.bar_right_eye.setTextVisible(False)
        self.bar_right_eye.setFixedHeight(5)
        self.bar_right_eye.setStyleSheet("QProgressBar { background: #1E293B; border-radius: 2px; } QProgressBar::chunk { background: #00F2FE; border-radius: 2px; }")
        eyes_layout.addWidget(self.bar_right_eye)

        vbox.addWidget(eyes_card)

        # 4. 2.0s Emergency Timer Ring
        self.sec_hdr_alarm = self._make_section_header("2.0s MICRO-SLEEP ALARM")
        vbox.addWidget(self.sec_hdr_alarm)
        self.emergency_timer_widget = ChromeEmergencyTimerWidget()
        vbox.addWidget(self.emergency_timer_widget, alignment=Qt.AlignCenter)

        vbox.addStretch()
        return panel

    def _build_bottom_strip(self) -> QWidget:
        strip = QFrame()
        strip.setStyleSheet(f"""
            QFrame {{
                background: {BG_CHROME_PANEL};
                border: 1px solid {BORDER_DARK};
                border-radius: 8px;
            }}
        """)
        hbox = QHBoxLayout(strip)
        hbox.setContentsMargins(16, 8, 16, 8)
        hbox.setSpacing(16)

        metrics_grid = QGridLayout()
        metrics_grid.setSpacing(8)

        self.lbl_drive_time = QLabel("DRIVE TIME: 00:00:00")
        self.lbl_drive_time.setStyleSheet("font-family: Consolas; font-weight: bold; font-size: 11px; color: #38BDF8;")
        metrics_grid.addWidget(self.lbl_drive_time, 0, 0)

        self.lbl_blinks = QLabel("BLINKS: 0 (0.0/min)")
        self.lbl_blinks.setStyleSheet("font-family: Consolas; font-weight: bold; font-size: 11px; color: #F1F5F9;")
        metrics_grid.addWidget(self.lbl_blinks, 0, 1)

        self.lbl_microsleeps = QLabel("DROWSY EVENTS: 0")
        self.lbl_microsleeps.setStyleSheet("font-family: Consolas; font-weight: bold; font-size: 11px; color: #F59E0B;")
        metrics_grid.addWidget(self.lbl_microsleeps, 1, 0)

        self.lbl_distractions = QLabel("DISTRACTIONS: 0")
        self.lbl_distractions.setStyleSheet("font-family: Consolas; font-size: 11px; font-weight: bold; color: #34D399;")
        metrics_grid.addWidget(self.lbl_distractions, 1, 1)

        self.lbl_yawns = QLabel("YAWNS: 0 (MAR: 0.00)")
        self.lbl_yawns.setStyleSheet("font-family: Consolas; font-size: 11px; font-weight: bold; color: #F59E0B;")
        metrics_grid.addWidget(self.lbl_yawns, 2, 0)

        self.lbl_fatigue_tier = QLabel("TIER: ALERT (0/100)")
        self.lbl_fatigue_tier.setStyleSheet("font-family: Consolas; font-size: 11px; font-weight: bold; color: #38BDF8;")
        metrics_grid.addWidget(self.lbl_fatigue_tier, 2, 1)

        hbox.addLayout(metrics_grid, stretch=3)

        self.vital_waveform = ChromeVitalWaveformWidget()
        hbox.addWidget(self.vital_waveform, stretch=7)

        return strip

    def _make_section_header(self, text: str) -> QLabel:
        lbl = QLabel(text)
        lbl.setStyleSheet("font-size: 8px; font-weight: bold; letter-spacing: 1.5px; color: #64748B; margin-top: 2px;")
        return lbl

    def _build_trip_safety_page(self) -> QWidget:
        page = QFrame()
        page.setStyleSheet(f"background: {BG_CHROME_CARD}; border: 1px solid {BORDER_DARK}; border-radius: 8px; padding: 24px;")
        vbox = QVBoxLayout(page)
        vbox.setSpacing(16)

        self.trip_title_lbl = QLabel("TRIP SAFETY & FATIGUE SCOREBOARD")
        self.trip_title_lbl.setStyleSheet(f"font-size: 18px; font-weight: bold; color: {CHROME_WHITE.name()};")
        vbox.addWidget(self.trip_title_lbl)

        self.trip_desc_lbl = QLabel("Comprehensive telemetry overview of driver alertness, mirror scans, oral yawns, and road gaze focus.")
        self.trip_desc_lbl.setStyleSheet("color: #94A3B8; font-size: 12px; margin-bottom: 8px;")
        self.trip_desc_lbl.setWordWrap(True)
        vbox.addWidget(self.trip_desc_lbl)

        grid = QGridLayout()
        grid.setSpacing(14)

        self._trip_card_titles: List[Tuple[QLabel, str]] = []

        def _make_metric_card(title_key: str, val_text: str, color_hex: str):
            c = QFrame()
            c.setStyleSheet("background: #090E17; border: 1px solid #1E293B; border-radius: 8px; padding: 14px;")
            l = QVBoxLayout(c)
            t = QLabel(tr(self.lang, title_key))
            t.setStyleSheet("font-size: 9px; font-weight: bold; letter-spacing: 1px; color: #64748B;")
            v = QLabel(val_text)
            v.setStyleSheet(f"font-size: 19px; font-weight: bold; font-family: Consolas; color: {color_hex}; margin-top: 4px;")
            l.addWidget(t)
            l.addWidget(v)
            self._trip_card_titles.append((t, title_key))
            return c, v

        c_time, self.trip_card_time = _make_metric_card("card_drive_time", "00:00:00", "#38BDF8")
        c_blink, self.trip_card_blinks = _make_metric_card("card_blink_rate", "0.0 / min", "#F1F5F9")
        c_sleep, self.trip_card_microsleeps = _make_metric_card("card_microsleeps", "0 EVENTS", "#FF1E56")
        c_dist, self.trip_card_distractions = _make_metric_card("card_distractions", "0 EVENTS", "#F59E0B")
        c_yawn, self.trip_card_yawns = _make_metric_card("card_yawns", "0 YAWNS", "#F59E0B")
        c_score, self.trip_card_score = _make_metric_card("card_fatigue_idx", "0 / 100", "#34D399")
        c_alert, self.trip_card_alertness = _make_metric_card("card_alertness", "100%", "#10B981")
        c_focus, self.trip_card_focus = _make_metric_card("card_road_focus", "FORWARD ROAD", "#00F2FE")

        grid.addWidget(c_time, 0, 0)
        grid.addWidget(c_blink, 0, 1)
        grid.addWidget(c_sleep, 0, 2)
        grid.addWidget(c_dist, 0, 3)
        grid.addWidget(c_yawn, 1, 0)
        grid.addWidget(c_score, 1, 1)
        grid.addWidget(c_alert, 1, 2)
        grid.addWidget(c_focus, 1, 3)

        vbox.addLayout(grid)

        verdict_card = QFrame()
        verdict_card.setStyleSheet("background: #090E17; border: 1px solid #1E293B; border-radius: 8px; padding: 14px; margin-top: 6px;")
        v_layout = QVBoxLayout(verdict_card)
        self.trip_verdict_title_lbl = QLabel("AI COPILOT VERDICT & ADVISORY")
        self.trip_verdict_title_lbl.setStyleSheet("font-size: 10px; font-weight: bold; letter-spacing: 1.2px; color: #38BDF8;")
        self.trip_verdict_lbl = QLabel("Optimal Driver Status: High vigilance detected. Gaze is locked on the road ahead with healthy mirror scans.")
        self.trip_verdict_lbl.setStyleSheet("font-size: 12px; color: #E2E8F0; margin-top: 4px; font-weight: bold;")
        self.trip_verdict_lbl.setWordWrap(True)
        v_layout.addWidget(self.trip_verdict_title_lbl)
        v_layout.addWidget(self.trip_verdict_lbl)
        vbox.addWidget(verdict_card)

        # Euro NCAP EDR Black-Box CSV Export Row
        export_row = QHBoxLayout()
        export_row.setSpacing(12)
        self.btn_export = QPushButton("📥 EXPORT BLACK-BOX TELEMETRY (CSV)")
        self.btn_export.setStyleSheet(f"""
            QPushButton {{
                background: rgba(0, 242, 254, 0.12);
                border: 1px solid #00F2FE;
                color: #00F2FE;
                font-weight: bold;
                padding: 11px 16px;
                border-radius: 6px;
                font-size: 10px;
            }}
            QPushButton:hover {{
                background: #00F2FE;
                color: #07090E;
            }}
        """)
        self.btn_export.clicked.connect(self._export_telemetry_csv)
        export_row.addWidget(self.btn_export, stretch=2)

        self.export_status_lbl = QLabel("Euro NCAP compliant session audit log (ready to export)")
        self.export_status_lbl.setStyleSheet("color: #94A3B8; font-size: 10px;")
        self.export_status_lbl.setWordWrap(True)
        export_row.addWidget(self.export_status_lbl, stretch=3)
        vbox.addLayout(export_row)

        vbox.addStretch()
        return page

    def _export_telemetry_csv(self):
        if not self.telemetry_history:
            self.export_status_lbl.setText(tr(self.lang, "export_empty"))
            self.shield_status_lbl.setText(tr(self.lang, "export_empty"))
            self._set_style_cached(self.shield_status_lbl, "_last_shield_style", "background: rgba(245, 158, 11, 0.2); border: 1px solid #F59E0B; border-radius: 14px; padding: 5px 14px; font-size: 10px; font-weight: bold; color: #F59E0B;")
            return

        filename = f"journey_telemetry_{int(time.time())}.csv"
        try:
            fieldnames = list(self.telemetry_history[0].keys())
            with open(filename, mode="w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(self.telemetry_history)

            saved_msg = tr(self.lang, "export_saved", count=len(self.telemetry_history), filename=filename)
            self.export_status_lbl.setText(saved_msg)
            self.shield_status_lbl.setText(saved_msg)
            self._set_style_cached(self.shield_status_lbl, "_last_shield_style", "background: rgba(16, 185, 129, 0.2); border: 1px solid #10B981; border-radius: 14px; padding: 5px 14px; font-size: 10px; font-weight: bold; color: #34D399;")
            print(f"[Sentinel] Exported {len(self.telemetry_history)} telemetry rows to {os.path.abspath(filename)}")
        except Exception as e:
            self.export_status_lbl.setText(tr(self.lang, "export_failed", err=e))

    def _build_ai_brain_page(self) -> QWidget:
        page = QFrame()
        page.setStyleSheet(f"background: {BG_CHROME_CARD}; border: 1px solid {BORDER_DARK}; border-radius: 8px; padding: 24px;")
        vbox = QVBoxLayout(page)

        self.guide_title_lbl = QLabel("HOW THE SENTINEL COPILOT PROTECTS YOU")
        self.guide_title_lbl.setStyleSheet(f"font-size: 18px; font-weight: bold; color: {CHROME_WHITE.name()};")
        vbox.addWidget(self.guide_title_lbl)

        self.guide_desc_lbl = QLabel("Sentinel acts as an intelligent co-driver, tracking your alertness and head orientation while fully respecting normal mirror checks.")
        self.guide_desc_lbl.setStyleSheet("color: #94A3B8; font-size: 12px; margin-bottom: 20px;")
        self.guide_desc_lbl.setWordWrap(True)
        vbox.addWidget(self.guide_desc_lbl)

        cards_layout = QGridLayout()
        cards_layout.setSpacing(14)

        self._guide_cards: List[Tuple[QLabel, QLabel, str, str]] = []
        guide_specs = [
            (0, 0, "#F59E0B", "guide_c1_t", "guide_c1_p"),
            (0, 1, "#FF1E56", "guide_c2_t", "guide_c2_p"),
            (1, 0, "#00F2FE", "guide_c3_t", "guide_c3_p"),
            (1, 1, "#10B981", "guide_c4_t", "guide_c4_p"),
            (2, 0, "#C084FC", "guide_c5_t", "guide_c5_p"),
            (2, 1, "#00F2FE", "guide_c6_t", "guide_c6_p"),
        ]
        for row_i, col_i, col_hex, t_key, p_key in guide_specs:
            card = QFrame()
            card.setStyleSheet("background: #090E17; border: 1px solid #1E293B; border-radius: 6px; padding: 14px;")
            cl = QVBoxLayout(card)
            t_lbl = QLabel(tr(self.lang, t_key))
            t_lbl.setStyleSheet(f"font-weight: bold; color: {col_hex}; font-size: 12px;")
            t_lbl.setWordWrap(True)
            p_lbl = QLabel(tr(self.lang, p_key))
            p_lbl.setStyleSheet("color: #94A3B8; font-size: 11px;")
            p_lbl.setWordWrap(True)
            cl.addWidget(t_lbl)
            cl.addWidget(p_lbl)
            cards_layout.addWidget(card, row_i, col_i)
            self._guide_cards.append((t_lbl, p_lbl, t_key, p_key))

        vbox.addLayout(cards_layout)
        vbox.addStretch()
        return page

    def _build_settings_page(self) -> QWidget:
        page = QFrame()
        page.setStyleSheet(f"""
            QFrame {{
                background: {BG_CHROME_CARD};
                border: 1px solid {BORDER_DARK};
                border-radius: 8px;
                padding: 24px;
            }}
            QSlider::groove:horizontal {{
                height: 6px;
                background: #1E293B;
                border-radius: 3px;
            }}
            QSlider::sub-page:horizontal {{
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #0072FF, stop:1 #00F2FE);
                border-radius: 3px;
            }}
            QSlider::handle:horizontal {{
                background: #FFFFFF;
                border: 2px solid #00F2FE;
                width: 16px;
                margin-top: -5px;
                margin-bottom: -5px;
                border-radius: 8px;
            }}
            QSlider::handle:horizontal:hover {{
                background: #00F2FE;
                border-color: #FFFFFF;
            }}
        """)
        vbox = QVBoxLayout(page)
        vbox.setSpacing(14)

        self.set_title_lbl = QLabel("COPILOT SENSITIVITY & PREFERENCES")
        self.set_title_lbl.setStyleSheet(f"font-size: 18px; font-weight: bold; color: {CHROME_WHITE.name()};")
        vbox.addWidget(self.set_title_lbl)

        self.set_desc_lbl = QLabel("Fine-tune closure thresholds, distraction intervals, language, and optical baseline tracking.")
        self.set_desc_lbl.setStyleSheet("color: #94A3B8; font-size: 11px; margin-bottom: 8px;")
        self.set_desc_lbl.setWordWrap(True)
        vbox.addWidget(self.set_desc_lbl)

        # Slider 1: EAR
        row1 = QHBoxLayout()
        self.set_ear_lbl = QLabel("Eye Openness Sensitivity (EAR Threshold):")
        self.set_ear_lbl.setStyleSheet("color: #E2E8F0; font-weight: bold; font-size: 11px;")
        self.val1_lbl = QLabel("0.24")
        self.val1_lbl.setStyleSheet("color: #00F2FE; font-weight: bold; font-family: Consolas; font-size: 12px;")
        row1.addWidget(self.set_ear_lbl)
        row1.addStretch()
        row1.addWidget(self.val1_lbl)
        vbox.addLayout(row1)

        self.slider_ear = QSlider(Qt.Horizontal)
        self.slider_ear.setRange(15, 35)
        self.slider_ear.setValue(24)
        self.slider_ear.valueChanged.connect(lambda v: self.val1_lbl.setText(f"{v / 100.0:.2f}"))
        vbox.addWidget(self.slider_ear)

        # Slider 2: Distraction
        row2 = QHBoxLayout()
        self.set_dist_lbl = QLabel("Distraction Warning Threshold (Continuous Away):")
        self.set_dist_lbl.setStyleSheet("color: #E2E8F0; font-weight: bold; font-size: 11px;")
        self.val2_lbl = QLabel("1.80s")
        self.val2_lbl.setStyleSheet("color: #F59E0B; font-weight: bold; font-family: Consolas; font-size: 12px;")
        row2.addWidget(self.set_dist_lbl)
        row2.addStretch()
        row2.addWidget(self.val2_lbl)
        vbox.addLayout(row2)

        self.slider_dist = QSlider(Qt.Horizontal)
        self.slider_dist.setRange(12, 35)
        self.slider_dist.setValue(18)
        self.slider_dist.valueChanged.connect(lambda v: self.val2_lbl.setText(f"{v / 10.0:.1f}s"))
        vbox.addWidget(self.slider_dist)

        # Slider 3: Micro-sleep
        row3 = QHBoxLayout()
        self.set_emerg_lbl = QLabel("Micro-Sleep Alarm Trigger Time:")
        self.set_emerg_lbl.setStyleSheet("color: #E2E8F0; font-weight: bold; font-size: 11px;")
        self.val3_lbl = QLabel("2.00s")
        self.val3_lbl.setStyleSheet("color: #FF1E56; font-weight: bold; font-family: Consolas; font-size: 12px;")
        row3.addWidget(self.set_emerg_lbl)
        row3.addStretch()
        row3.addWidget(self.val3_lbl)
        vbox.addLayout(row3)

        self.slider_emerg = QSlider(Qt.Horizontal)
        self.slider_emerg.setRange(80, 250)
        self.slider_emerg.setValue(200)
        self.slider_emerg.valueChanged.connect(lambda v: self.val3_lbl.setText(f"{v / 100.0:.2f}s"))
        vbox.addWidget(self.slider_emerg)

        # Button row
        btn_row = QHBoxLayout()
        self.save_btn = QPushButton("SAVE SENSITIVITY PREFERENCES")
        self.save_btn.setStyleSheet(f"""
            QPushButton {{
                background: {COLOR_CYAN_GLOW.name()};
                color: #07090E;
                font-weight: bold;
                padding: 12px;
                border-radius: 6px;
            }}
            QPushButton:hover {{
                background: #38BDF8;
                color: #FFFFFF;
            }}
        """)
        self.save_btn.clicked.connect(self._apply_settings)
        btn_row.addWidget(self.save_btn, stretch=2)

        self.calib_btn2 = QPushButton("🎯 CALIBRATE RESTING GAZE")
        self.calib_btn2.setStyleSheet("""
            QPushButton {
                background: rgba(0, 242, 254, 0.15);
                border: 1px solid #00F2FE;
                color: #00F2FE;
                font-weight: bold;
                padding: 12px;
                border-radius: 6px;
            }
            QPushButton:hover {
                background: rgba(0, 242, 254, 0.3);
                color: #FFFFFF;
            }
        """)
        self.calib_btn2.clicked.connect(self._on_calibrate_clicked)
        btn_row.addWidget(self.calib_btn2, stretch=1)

        vbox.addLayout(btn_row)
        vbox.addStretch()
        return page

    def apply_language(self, lang_code: str):
        """Switches UI text, typography, and full Qt RTL/LTR layout direction live."""
        if not lang_code:
            lang_code = "en"
        self.lang = lang_code
        rtl = is_rtl(lang_code)
        ui_font = get_ui_font_family(lang_code)
        mono_font = get_mono_font_family(lang_code)
        ls_title = "0px" if rtl else "2px"
        ls_sub = "0px" if rtl else "1.5px"
        ls_btn = "0px" if rtl else "1px"
        btn_align = "right" if rtl else "left"

        # 1. Flip Qt Layout Direction globally + on MainWindow
        direction = Qt.RightToLeft if rtl else Qt.LeftToRight
        app = QApplication.instance()
        if app is not None:
            app.setLayoutDirection(direction)
            app.setFont(QFont(ui_font, 10))
        self.setLayoutDirection(direction)

        # Keep language selector dropdown synchronized if apply_language was called programmatically
        idx = self.lang_combo.findData(lang_code)
        if idx >= 0 and self.lang_combo.currentIndex() != idx:
            self.lang_combo.blockSignals(True)
            self.lang_combo.setCurrentIndex(idx)
            self.lang_combo.blockSignals(False)

        # 2. Update root stylesheet with verified Arabic/Kurdish Sorani font
        self.setStyleSheet(f"""
            QMainWindow {{ background: {BG_OBSIDIAN}; }}
            QWidget {{ color: #F1F5F9; font-family: '{ui_font}', sans-serif; }}
            QLabel {{ font-size: 11px; }}
            QFrame {{ border: none; }}
        """)

        # 3. Window & Top Bar
        self.setWindowTitle(tr(lang_code, "window_title"))
        self.title_lbl.setText(tr(lang_code, "brand_title"))
        self.title_lbl.setStyleSheet(f"font-size: 15px; font-weight: bold; letter-spacing: {ls_title}; color: {CHROME_WHITE.name()};")
        self.sub_lbl.setText(tr(lang_code, "brand_sub"))
        self.sub_lbl.setStyleSheet(f"font-size: {'10px' if rtl else '8px'}; color: #64748B; letter-spacing: {ls_sub};")
        self.shield_status_lbl.setText(tr(lang_code, "shield_active"))
        self.cam_pill.setText(tr(lang_code, "cam_pill"))
        if self.worker.device.type == "cuda":
            import torch
            gpu_short = torch.cuda.get_device_name(0).replace("NVIDIA GeForce ", "").replace(" Laptop GPU", "")
            self.gpu_pill.setText(tr(lang_code, "gpu_pill_cuda", gpu=gpu_short))
        else:
            self.gpu_pill.setText(tr(lang_code, "gpu_pill_cpu"))
        self.fps_lbl.setText(tr(lang_code, "fps_pill", fps="--"))

        # 4. Left Rail (becomes Right Rail automatically in RTL!)
        self.left_rail.setStyleSheet(f"""
            QFrame {{
                background: {BG_CHROME_PANEL};
                border: 1px solid {BORDER_DARK};
                border-radius: 8px;
            }}
            QPushButton {{
                background: transparent;
                border: 1px solid transparent;
                border-radius: 6px;
                padding: 11px 12px;
                text-align: {btn_align};
                font-size: {'11px' if rtl else '10px'};
                font-weight: bold;
                letter-spacing: {ls_btn};
                color: #94A3B8;
            }}
            QPushButton:hover {{
                background: #1E293B;
                color: #F8FAFC;
                border-color: #334155;
            }}
            QPushButton:checked {{
                background: rgba(0, 242, 254, 0.12);
                border-color: {COLOR_CYAN_GLOW.name()};
                color: {COLOR_CYAN_GLOW.name()};
            }}
        """)
        self.dock_lbl.setText(tr(lang_code, "nav_dock"))
        self.dock_lbl.setStyleSheet(f"font-size: {'10px' if rtl else '8px'}; font-weight: bold; letter-spacing: {ls_sub}; color: #475569; margin-bottom: 4px;")
        self.btn_nav_hud.setText(tr(lang_code, "nav_hud"))
        self.btn_nav_analytics.setText(tr(lang_code, "nav_analytics"))
        self.btn_nav_model.setText(tr(lang_code, "nav_model"))
        self.btn_nav_settings.setText(tr(lang_code, "nav_settings"))
        self.tools_lbl.setText(tr(lang_code, "diag_controls"))
        self.tools_lbl.setStyleSheet(f"font-size: {'10px' if rtl else '8px'}; font-weight: bold; letter-spacing: {ls_sub}; color: #475569; margin-bottom: 2px;")

        self.btn_calib.setText(tr(lang_code, "btn_calib_gaze"))
        self.btn_calib.setStyleSheet(f"""
            QPushButton {{
                background: rgba(0, 242, 254, 0.12);
                border: 1px solid #00F2FE;
                border-radius: 6px;
                padding: 10px 10px;
                text-align: center;
                font-size: {'11px' if rtl else '9px'};
                font-weight: bold;
                letter-spacing: 0px;
                color: #00F2FE;
            }}
            QPushButton:hover {{ background: rgba(0, 242, 254, 0.25); color: #FFFFFF; border-color: #38BDF8; }}
            QPushButton:pressed {{ background: #00F2FE; color: #07090E; }}
        """)
        self.btn_test_audio.setText(tr(lang_code, "btn_test_alarm"))
        self.btn_test_audio.setStyleSheet(f"background: rgba(245, 158, 11, 0.15); border: 1px solid #F59E0B; color: #F59E0B; text-align: center; border-radius: 6px; font-size: {'11px' if rtl else '9px'}; font-weight: bold; padding: 10px 10px;")
        self.mute_check.setText(tr(lang_code, "btn_mute"))
        self.mute_check.setStyleSheet(f"font-size: {'11px' if rtl else '9px'}; font-weight: bold; color: #94A3B8; padding: 4px;")

        # 5. Right Panel Headers & Eye Labels
        hdr_style = f"font-size: {'10px' if rtl else '8px'}; font-weight: bold; letter-spacing: {ls_sub}; color: #64748B; margin-top: 2px;"
        for hdr, key in (
            (self.sec_hdr_vigilance, "sec_vigilance"),
            (self.sec_hdr_gaze, "sec_gaze"),
            (self.sec_hdr_aperture, "sec_aperture"),
            (self.sec_hdr_alarm, "sec_alarm_ring"),
        ):
            hdr.setText(tr(lang_code, key))
            hdr.setStyleSheet(hdr_style)
        self.lbl_left_eye_title.setText(tr(lang_code, "left_eye"))
        self.lbl_right_eye_title.setText(tr(lang_code, "right_eye"))
        self.lbl_l_state.setText(tr(lang_code, "eye_open_pct", pct=100))
        self.lbl_r_state.setText(tr(lang_code, "eye_open_pct", pct=100))

        # 6. Bottom Strip (uses verified RTL font in Arabic/Sorani so zero broken glyphs)
        self.lbl_drive_time.setText(tr(lang_code, "drive_time", time="00:00:00"))
        self.lbl_drive_time.setStyleSheet(f"font-family: '{mono_font}'; font-weight: bold; font-size: 11px; color: #38BDF8;")
        self.lbl_blinks.setText(tr(lang_code, "blinks", total=0, bpm=0.0))
        self.lbl_blinks.setStyleSheet(f"font-family: '{mono_font}'; font-weight: bold; font-size: 11px; color: #F1F5F9;")
        self.lbl_microsleeps.setText(tr(lang_code, "drowsy_events", count=0))
        self.lbl_microsleeps.setStyleSheet(f"font-family: '{mono_font}'; font-weight: bold; font-size: 11px; color: #F59E0B;")
        self.lbl_distractions.setText(tr(lang_code, "distractions", count=0))
        self.lbl_distractions.setStyleSheet(f"font-family: '{mono_font}'; font-weight: bold; font-size: 11px; color: #34D399;")
        self.lbl_yawns.setText(tr(lang_code, "yawns_idle", count=0, mar=0.0))
        self.lbl_yawns.setStyleSheet(f"font-family: '{mono_font}'; font-weight: bold; font-size: 11px; color: #F59E0B;")
        self.lbl_fatigue_tier.setText(tr(lang_code, "fatigue_tier", tier=tr(lang_code, "tier_alert"), score=0))
        self.lbl_fatigue_tier.setStyleSheet(f"font-family: '{mono_font}'; font-weight: bold; font-size: 11px; color: #38BDF8;")

        # 7. Trip Safety Page
        self.trip_title_lbl.setText(tr(lang_code, "trip_title"))
        self.trip_desc_lbl.setText(tr(lang_code, "trip_desc"))
        for t_lbl, t_key in self._trip_card_titles:
            t_lbl.setText(tr(lang_code, t_key))
            t_lbl.setStyleSheet(f"font-size: {'10px' if rtl else '9px'}; font-weight: bold; letter-spacing: {ls_btn}; color: #64748B;")
        self.trip_card_blinks.setText(f"0.0 {tr(lang_code, 'unit_min')}")
        self.trip_card_microsleeps.setText(tr(lang_code, "unit_events", count=0))
        self.trip_card_distractions.setText(tr(lang_code, "unit_events", count=0))
        self.trip_card_yawns.setText(tr(lang_code, "unit_yawns", count=0))
        self.trip_card_focus.setText(translate_focus_state(lang_code, "FORWARD ROAD"))
        for val_lbl, col_hex in (
            (self.trip_card_time, "#38BDF8"), (self.trip_card_blinks, "#F1F5F9"),
            (self.trip_card_microsleeps, "#FF1E56"), (self.trip_card_distractions, "#F59E0B"),
            (self.trip_card_yawns, "#F59E0B"), (self.trip_card_score, "#34D399"),
            (self.trip_card_alertness, "#10B981"), (self.trip_card_focus, "#00F2FE"),
        ):
            val_lbl.setStyleSheet(f"font-size: 18px; font-weight: bold; font-family: '{mono_font}'; color: {col_hex}; margin-top: 4px;")
        self.trip_verdict_title_lbl.setText(tr(lang_code, "verdict_title"))
        self.trip_verdict_title_lbl.setStyleSheet(f"font-size: {'11px' if rtl else '10px'}; font-weight: bold; letter-spacing: {ls_btn}; color: #38BDF8;")
        self.trip_verdict_lbl.setText(tr(lang_code, "verdict_default"))
        self.btn_export.setText(tr(lang_code, "btn_export_csv"))
        self.export_status_lbl.setText(tr(lang_code, "export_ready"))

        # 8. Guide Page
        self.guide_title_lbl.setText(tr(lang_code, "guide_title"))
        self.guide_desc_lbl.setText(tr(lang_code, "guide_desc"))
        for t_lbl, p_lbl, t_key, p_key in self._guide_cards:
            t_lbl.setText(tr(lang_code, t_key))
            p_lbl.setText(tr(lang_code, p_key))

        # 9. Settings Page
        self.set_title_lbl.setText(tr(lang_code, "set_title"))
        self.set_desc_lbl.setText(tr(lang_code, "set_desc"))
        self.set_ear_lbl.setText(tr(lang_code, "set_ear_lbl"))
        self.set_dist_lbl.setText(tr(lang_code, "set_dist_lbl"))
        self.set_emerg_lbl.setText(tr(lang_code, "set_emerg_lbl"))
        self.save_btn.setText(tr(lang_code, "btn_save_prefs"))
        self.calib_btn2.setText(tr(lang_code, "btn_calib_rest"))

        # 10. Propagate to custom QPainter widgets
        self.camera_hud.set_language(lang_code)
        self.vigilance_core.set_language(lang_code)
        self.gaze_widget.set_language(lang_code)
        self.emergency_timer_widget.set_language(lang_code)
        self.vital_waveform.set_language(lang_code)

    def _apply_settings(self):
        ear_val = self.slider_ear.value() / 100.0
        dist_val = self.slider_dist.value() / 10.0
        emerg_val = self.slider_emerg.value() / 100.0
        self.worker.update_sensitivity(ear_val, 0.60, 0.55, emerg_val, dist_val)
        self.emergency_timer_widget.set_threshold(emerg_val)
        self.shield_status_lbl.setText(tr(self.lang, "btn_saved_prefs"))
        saved_style = "background: rgba(16, 185, 129, 0.2); border: 1px solid #10B981; border-radius: 14px; padding: 5px 14px; font-size: 10px; font-weight: bold; color: #34D399;"
        self._set_style_cached(self.shield_status_lbl, "_last_shield_style", saved_style)

    def _set_style_cached(self, widget: QWidget, cache_attr: str, style: str):
        """Avoids redundant 30Hz Qt CSS repolishing when widget style hasn't changed."""
        if getattr(self, cache_attr, None) != style:
            setattr(self, cache_attr, style)
            widget.setStyleSheet(style)

    @Slot(QImage, TelemetrySnapshot)
    def on_frame_received(self, q_img: QImage, tel: TelemetrySnapshot):
        try:
            lang = self.lang
            mono_font = get_mono_font_family(lang)
            self.camera_hud.update_frame(q_img, tel)
            self.fps_lbl.setText(tr(lang, "fps_pill", fps=tel.fps))

            # 1. Update Liquid Chrome Vigilance Core
            self.vigilance_core.set_alertness(tel.fatigue_score, tel.alert_level, tel.alert_reason)

            # 2. Update Gaze & Mirror Awareness Card
            self.gaze_widget.set_gaze(
                tel.distraction_state,
                tel.distraction_duration,
                tel.head_yaw,
                tel.eye_gaze_h,
                tel.eye_gaze_v,
                tel.eye_gaze_sector
            )

            # 3. Update Eye Aperture Bars
            self.bar_left_eye.setValue(tel.left_eye.aperture_pct)
            self.bar_right_eye.setValue(tel.right_eye.aperture_pct)

            l_txt = tr(lang, "eye_closed") if tel.left_eye.state == "DROWSY" else tr(lang, "eye_open_pct", pct=tel.left_eye.aperture_pct)
            r_txt = tr(lang, "eye_closed") if tel.right_eye.state == "DROWSY" else tr(lang, "eye_open_pct", pct=tel.right_eye.aperture_pct)
            l_col = "#FF1E56" if tel.left_eye.state == "DROWSY" else "#34D399"
            r_col = "#FF1E56" if tel.right_eye.state == "DROWSY" else "#34D399"

            self.lbl_l_state.setText(l_txt)
            self._set_style_cached(self.lbl_l_state, "_last_l_style", f"font-weight: bold; color: {l_col}; font-size: 11px;")
            self.lbl_r_state.setText(r_txt)
            self._set_style_cached(self.lbl_r_state, "_last_r_style", f"font-weight: bold; color: {r_col}; font-size: 11px;")

            # 4. Update Emergency Timer Ring
            self.emergency_timer_widget.set_duration(tel.closure_duration, tel.is_closed)

            # 5. Top Bar Shield Indicator (cached stylesheet to eliminate 30Hz CSS repolish overhead)
            if tel.alert_level == 3:
                if tel.alert_reason == "FACE_LOST_WHILE_DROWSY":
                    self.shield_status_lbl.setText(tr(lang, "shield_face_lost_drowsy"))
                elif tel.alert_reason == "EYE_DISTRACTION":
                    self.shield_status_lbl.setText(tr(lang, "shield_eye_dist"))
                elif tel.alert_reason == "DISTRACTION":
                    self.shield_status_lbl.setText(tr(lang, "shield_head_dist"))
                elif tel.alert_reason == "FATIGUE":
                    self.shield_status_lbl.setText(tr(lang, "shield_fatigue"))
                else:
                    self.shield_status_lbl.setText(tr(lang, "shield_microsleep"))
                shield_style = "background: #FF1E56; color: white; border-radius: 14px; padding: 5px 14px; font-size: 10px; font-weight: bold;"
            elif tel.alert_reason in ("NO_FACE", "TRACKING_DROPOUT"):
                self.shield_status_lbl.setText(tr(lang, "shield_no_face"))
                shield_style = "background: rgba(245, 158, 11, 0.25); border: 1px solid #F59E0B; border-radius: 14px; padding: 5px 14px; font-size: 10px; font-weight: bold; color: #F59E0B;"
            elif tel.distraction_state == "LOOKING DOWN (PHONE)" or tel.eye_gaze_sector == "LOOKING DOWN (PHONE)":
                self.shield_status_lbl.setText(tr(lang, "shield_phone"))
                shield_style = "background: rgba(245, 158, 11, 0.25); border: 1px solid #F59E0B; border-radius: 14px; padding: 5px 14px; font-size: 10px; font-weight: bold; color: #F59E0B;"
            elif tel.alert_reason == "COFFEE_ADVISORY" or tel.is_yawning:
                self.shield_status_lbl.setText(tr(lang, "shield_yawn", count=tel.yawn_count))
                shield_style = "background: rgba(245, 158, 11, 0.25); border: 1px solid #F59E0B; border-radius: 14px; padding: 5px 14px; font-size: 10px; font-weight: bold; color: #F59E0B;"
            elif tel.alert_level == 2:
                self.shield_status_lbl.setText(tr(lang, "shield_early_fatigue"))
                shield_style = "background: rgba(245, 158, 11, 0.2); border: 1px solid #F59E0B; border-radius: 14px; padding: 5px 14px; font-size: 10px; font-weight: bold; color: #F59E0B;"
            elif tel.distraction_state == "MIRROR CHECK":
                self.shield_status_lbl.setText(tr(lang, "shield_mirror"))
                shield_style = "background: rgba(0, 242, 254, 0.15); border: 1px solid #00F2FE; border-radius: 14px; padding: 5px 14px; font-size: 10px; font-weight: bold; color: #00F2FE;"
            else:
                self.shield_status_lbl.setText(tr(lang, "shield_active"))
                shield_style = "background: rgba(16, 185, 129, 0.15); border: 1px solid #10B981; border-radius: 14px; padding: 5px 14px; font-size: 10px; font-weight: bold; color: #34D399;"
            self._set_style_cached(self.shield_status_lbl, "_last_shield_style", shield_style)

            # 6. Bottom Strip Summary
            sec = int(tel.session_elapsed_sec)
            h_str = f"{sec // 3600:02d}:{(sec % 3600) // 60:02d}:{sec % 60:02d}"
            self.lbl_drive_time.setText(tr(lang, "drive_time", time=h_str))
            self.lbl_blinks.setText(tr(lang, "blinks", total=tel.total_blinks, bpm=tel.blinks_per_min))
            self.lbl_microsleeps.setText(tr(lang, "drowsy_events", count=tel.microsleep_events))
            self.lbl_distractions.setText(tr(lang, "distractions", count=tel.distraction_events))

            yawn_str = tr(lang, "yawns_active", dur=tel.yawn_duration) if tel.is_yawning else tr(lang, "yawns_idle", count=tel.yawn_count, mar=tel.mar)
            self.lbl_yawns.setText(yawn_str)
            tier_col = "#FF1E56" if tel.fatigue_tier == "CRITICAL" else ("#F59E0B" if tel.fatigue_tier == "MODERATE" else "#38BDF8")
            self.lbl_fatigue_tier.setText(tr(lang, "fatigue_tier", tier=translate_tier(lang, tel.fatigue_tier), score=tel.composite_fatigue_score))
            self._set_style_cached(self.lbl_fatigue_tier, "_last_tier_style", f"font-family: '{mono_font}'; font-size: 11px; font-weight: bold; color: {tier_col};")

            self.vital_waveform.add_sample(tel.fatigue_score)

            # 7. Trip Safety Telemetry Scoreboard Cards
            alertness_val = int(np.clip((1.0 - tel.fatigue_score) * 100, 0, 100))
            self.trip_card_time.setText(h_str)
            self.trip_card_blinks.setText(f"{tel.blinks_per_min:.1f} {tr(lang, 'unit_min')}")
            self.trip_card_microsleeps.setText(tr(lang, "unit_events", count=tel.microsleep_events))
            self.trip_card_distractions.setText(tr(lang, "unit_events", count=tel.distraction_events))
            self.trip_card_yawns.setText(tr(lang, "unit_yawns", count=tel.yawn_count))
            self.trip_card_score.setText(f"{tel.composite_fatigue_score} / 100")
            self.trip_card_alertness.setText(f"{alertness_val}% ({self.vigilance_core.status_title})")
            self.trip_card_focus.setText(translate_focus_state(lang, tel.distraction_state))

            if tel.alert_level == 3:
                if tel.alert_reason == "FACE_LOST_WHILE_DROWSY":
                    v_txt = tr(lang, "verdict_face_lost_drowsy")
                elif tel.alert_reason == "EYE_DISTRACTION":
                    v_txt = tr(lang, "verdict_eye_dist")
                elif tel.alert_reason == "DISTRACTION":
                    v_txt = tr(lang, "verdict_head_dist")
                else:
                    v_txt = tr(lang, "verdict_microsleep")
            elif tel.alert_reason in ("NO_FACE", "TRACKING_DROPOUT"):
                v_txt = tr(lang, "verdict_no_face")
            elif tel.fatigue_tier == "MODERATE" or tel.is_yawning:
                v_txt = tr(lang, "verdict_moderate", count=tel.yawn_count)
            elif tel.distraction_state == "MIRROR CHECK":
                v_txt = tr(lang, "verdict_mirror")
            elif tel.distraction_state == "LOOKING DOWN (PHONE)" or tel.eye_gaze_sector == "LOOKING DOWN (PHONE)":
                v_txt = tr(lang, "verdict_phone")
            else:
                v_txt = tr(lang, "verdict_optimal")
            self.trip_verdict_lbl.setText(v_txt)

            # 8. Black-Box Telemetry Recording (5 Hz Sampling for Euro NCAP EDR)
            if tel.timestamp - self._last_log_time >= 0.20:
                self._last_log_time = tel.timestamp
                self.telemetry_history.append({
                    "timestamp": round(tel.timestamp, 3),
                    "session_elapsed_sec": round(tel.session_elapsed_sec, 2),
                    "fps": tel.fps,
                    "ear_left": tel.left_eye.ear,
                    "ear_right": tel.right_eye.ear,
                    "mar": tel.mar,
                    "head_yaw": tel.head_yaw,
                    "head_pitch": tel.head_pitch,
                    "head_roll": tel.head_roll,
                    "eye_gaze_h": tel.eye_gaze_h,
                    "eye_gaze_v": tel.eye_gaze_v,
                    "eye_gaze_sector": tel.eye_gaze_sector,
                    "closure_duration": tel.closure_duration,
                    "distraction_duration": tel.distraction_duration,
                    "distraction_state": tel.distraction_state,
                    "perclos_pct": tel.perclos_pct,
                    "composite_fatigue_score": tel.composite_fatigue_score,
                    "fatigue_tier": tel.fatigue_tier,
                    "alert_level": tel.alert_level,
                    "alert_reason": tel.alert_reason,
                })
        finally:
            self.worker.gui_busy = False

    @Slot(str)
    def on_worker_error(self, err_msg: str):
        self.shield_status_lbl.setText(tr(self.lang, "cam_warning", err=err_msg))
        self._set_style_cached(self.shield_status_lbl, "_last_shield_style", "background: #FF1E56; color: white; border-radius: 14px; padding: 5px 14px; font-size: 10px; font-weight: bold;")


def main():
    app = QApplication(sys.argv)
    window = SentinelMainWindow()
    window.show()
    sys.exit(app.exec())

if __name__ == "__main__":
    main()
