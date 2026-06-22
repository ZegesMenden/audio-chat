"""A modern Qt (PySide6) GUI for the peer-to-peer audio/video chat.

The GUI is a thin presentation layer over :class:`engine.CallEngine`. The
engine runs all networking/audio/video work on a background thread and reports
back through callbacks; those callbacks are forwarded onto the Qt event loop
via a small :class:`EngineSignals` bridge so all widget updates happen on the
main thread.
"""

from __future__ import annotations

import sys
from typing import Optional

import numpy as np
from PySide6.QtCore import Qt, QObject, Signal, QSize
from PySide6.QtGui import QImage, QPainter, QColor, QFont, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QWidget,
    QLabel,
    QLineEdit,
    QPushButton,
    QComboBox,
    QCheckBox,
    QVBoxLayout,
    QHBoxLayout,
    QFormLayout,
    QStackedWidget,
    QFrame,
    QSizePolicy,
    QMessageBox,
    QGraphicsDropShadowEffect,
)

from engine import CallEngine, CallConfig, list_audio_devices, local_ip_address


# ---------------------------------------------------------------------------
# Theme
# ---------------------------------------------------------------------------
ACCENT = "#5b8cff"
ACCENT_HOVER = "#6f9bff"
DANGER = "#ff5b6e"
DANGER_HOVER = "#ff7383"
BG = "#0f1117"
SURFACE = "#191c24"
SURFACE_2 = "#222633"
TEXT = "#e8eaf0"
MUTED = "#8a90a2"

STYLESHEET = f"""
QWidget {{
    background-color: {BG};
    color: {TEXT};
    font-family: "Segoe UI", "Inter", "Helvetica Neue", Arial, sans-serif;
    font-size: 14px;
}}
#Card {{
    background-color: {SURFACE};
    border-radius: 18px;
}}
#Title {{
    font-size: 26px;
    font-weight: 700;
    color: {TEXT};
}}
#Subtitle {{
    font-size: 14px;
    color: {MUTED};
}}
#SectionLabel {{
    color: {MUTED};
    font-size: 12px;
    font-weight: 600;
    letter-spacing: 1px;
}}
QLineEdit, QComboBox {{
    background-color: {SURFACE_2};
    border: 1px solid #2c3142;
    border-radius: 10px;
    padding: 10px 12px;
    color: {TEXT};
    selection-background-color: {ACCENT};
}}
QLineEdit:focus, QComboBox:focus {{
    border: 1px solid {ACCENT};
}}
QComboBox::drop-down {{ border: none; width: 24px; }}
QComboBox QAbstractItemView {{
    background-color: {SURFACE_2};
    border: 1px solid #2c3142;
    selection-background-color: {ACCENT};
    outline: none;
}}
QCheckBox {{ color: {TEXT}; spacing: 8px; }}
QCheckBox::indicator {{
    width: 18px; height: 18px;
    border-radius: 5px;
    border: 1px solid #3a4056;
    background: {SURFACE_2};
}}
QCheckBox::indicator:checked {{
    background: {ACCENT};
    border: 1px solid {ACCENT};
}}
QPushButton {{
    background-color: {SURFACE_2};
    border: none;
    border-radius: 10px;
    padding: 11px 16px;
    color: {TEXT};
    font-weight: 600;
}}
QPushButton:hover {{ background-color: #2b3142; }}
#Primary {{
    background-color: {ACCENT};
    color: white;
    font-size: 15px;
    padding: 13px 16px;
}}
#Primary:hover {{ background-color: {ACCENT_HOVER}; }}
#Primary:disabled {{ background-color: #313646; color: {MUTED}; }}
#Segment {{
    background-color: {SURFACE_2};
    border-radius: 10px;
    padding: 10px 18px;
    color: {MUTED};
    font-weight: 600;
}}
#Segment:checked {{
    background-color: {ACCENT};
    color: white;
}}
#Status {{ color: {MUTED}; font-size: 13px; }}
"""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def bgr_to_qimage(img: np.ndarray) -> QImage:
    """Convert an OpenCV BGR ndarray into an RGB QImage (owning its buffer)."""
    if img.ndim == 2:
        rgb = np.ascontiguousarray(np.stack([img] * 3, axis=-1))
    else:
        rgb = np.ascontiguousarray(img[:, :, ::-1])
    h, w, ch = rgb.shape
    qimg = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888)
    return qimg.copy()  # detach from the numpy buffer


class VideoWidget(QFrame):
    """Displays video frames, scaled to fit while preserving aspect ratio."""

    def __init__(self, placeholder: str = "", parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._image: Optional[QImage] = None
        self._placeholder = placeholder
        self.setMinimumSize(160, 120)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def set_frame(self, img: np.ndarray) -> None:
        self._image = bgr_to_qimage(img)
        self.update()

    def clear_frame(self) -> None:
        self._image = None
        self.update()

    def set_placeholder(self, text: str) -> None:
        self._placeholder = text
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802 (Qt naming)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)

        rect = self.rect()
        radius = 14
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#05060a"))
        painter.drawRoundedRect(rect, radius, radius)

        if self._image is not None and not self._image.isNull():
            scaled = self._image.scaled(
                rect.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            x = rect.x() + (rect.width() - scaled.width()) // 2
            y = rect.y() + (rect.height() - scaled.height()) // 2
            painter.drawImage(x, y, scaled)
        else:
            painter.setPen(QColor(MUTED))
            f = QFont(painter.font())
            f.setPointSize(12)
            painter.setFont(f)
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, self._placeholder)
        painter.end()


# ---------------------------------------------------------------------------
# Engine -> Qt bridge
# ---------------------------------------------------------------------------
class EngineSignals(QObject):
    local_frame = Signal(object)
    remote_frame = Signal(object)
    status = Signal(str)
    connected = Signal()
    error = Signal(str)
    stopped = Signal()


# ---------------------------------------------------------------------------
# Connection / setup page
# ---------------------------------------------------------------------------
class ConnectPage(QWidget):
    start_requested = Signal(object)  # emits a CallConfig

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._build()

    def _build(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(40, 40, 40, 40)
        outer.addStretch(1)

        card = QFrame()
        card.setObjectName("Card")
        card.setMaximumWidth(460)
        shadow = QGraphicsDropShadowEffect(blurRadius=40, xOffset=0, yOffset=12)
        shadow.setColor(QColor(0, 0, 0, 160))
        card.setGraphicsEffect(shadow)

        card_l = QVBoxLayout(card)
        card_l.setContentsMargins(32, 32, 32, 32)
        card_l.setSpacing(18)

        title = QLabel("Audio Chat")
        title.setObjectName("Title")
        subtitle = QLabel("Peer-to-peer voice & video, no servers in between.")
        subtitle.setObjectName("Subtitle")
        subtitle.setWordWrap(True)
        card_l.addWidget(title)
        card_l.addWidget(subtitle)

        # Mode segmented control.
        mode_label = QLabel("MODE")
        mode_label.setObjectName("SectionLabel")
        card_l.addWidget(mode_label)

        seg_row = QHBoxLayout()
        seg_row.setSpacing(8)
        self.host_btn = QPushButton("Host a call")
        self.join_btn = QPushButton("Join a call")
        for b in (self.host_btn, self.join_btn):
            b.setObjectName("Segment")
            b.setCheckable(True)
            b.setAutoExclusive(True)
            seg_row.addWidget(b)
        self.join_btn.setChecked(True)
        self.host_btn.clicked.connect(lambda: self._set_mode(host=True))
        self.join_btn.clicked.connect(lambda: self._set_mode(host=False))
        card_l.addLayout(seg_row)

        # Mode-specific fields.
        self.fields = QStackedWidget()
        self.fields.addWidget(self._build_host_fields())  # index 0
        self.fields.addWidget(self._build_join_fields())  # index 1
        card_l.addWidget(self.fields)

        # Audio device.
        dev_label = QLabel("MICROPHONE")
        dev_label.setObjectName("SectionLabel")
        card_l.addWidget(dev_label)
        self.device_combo = QComboBox()
        self._populate_devices()
        card_l.addWidget(self.device_combo)

        # Start options.
        opt_row = QHBoxLayout()
        self.camera_check = QCheckBox("Camera")
        self.camera_check.setChecked(True)
        self.mic_check = QCheckBox("Microphone")
        self.mic_check.setChecked(True)
        opt_row.addWidget(self.camera_check)
        opt_row.addWidget(self.mic_check)
        opt_row.addStretch(1)
        card_l.addLayout(opt_row)

        self.start_button = QPushButton("Start call")
        self.start_button.setObjectName("Primary")
        self.start_button.clicked.connect(self._on_start)
        card_l.addWidget(self.start_button)

        self.error_label = QLabel("")
        self.error_label.setStyleSheet(f"color: {DANGER};")
        self.error_label.setWordWrap(True)
        card_l.addWidget(self.error_label)

        center_row = QHBoxLayout()
        center_row.addStretch(1)
        center_row.addWidget(card)
        center_row.addStretch(1)
        outer.addLayout(center_row)
        outer.addStretch(1)

        self._set_mode(host=False)

    def _build_host_fields(self) -> QWidget:
        w = QWidget()
        form = QFormLayout(w)
        form.setContentsMargins(0, 0, 0, 0)
        form.setSpacing(10)

        self.host_port = QLineEdit()
        self.host_port.setPlaceholderText("e.g. 8008")
        form.addRow("Port", self.host_port)

        self.upnp_check = QCheckBox("Open the port automatically (UPnP)")
        form.addRow("", self.upnp_check)

        ip = local_ip_address()
        hint = QLabel(f"Your peer connects to  {ip}  on this port.\n(Use your public IP across the internet.)")
        hint.setObjectName("Subtitle")
        hint.setWordWrap(True)
        form.addRow("", hint)
        return w

    def _build_join_fields(self) -> QWidget:
        w = QWidget()
        form = QFormLayout(w)
        form.setContentsMargins(0, 0, 0, 0)
        form.setSpacing(10)

        self.join_ip = QLineEdit()
        self.join_ip.setPlaceholderText("Host address, e.g. 192.168.1.20")
        form.addRow("Host", self.join_ip)

        self.join_port = QLineEdit()
        self.join_port.setPlaceholderText("e.g. 8008")
        form.addRow("Port", self.join_port)
        return w

    def _populate_devices(self) -> None:
        self.device_combo.clear()
        devices = list_audio_devices()
        if not devices:
            self.device_combo.addItem("Default device", -1)
            return
        # -1 lets PvRecorder pick the system default.
        self.device_combo.addItem("Default device", -1)
        for idx, name in enumerate(devices):
            self.device_combo.addItem(name, idx)

    def _set_mode(self, host: bool) -> None:
        self.fields.setCurrentIndex(0 if host else 1)
        self.host_btn.setChecked(host)
        self.join_btn.setChecked(not host)
        self.upnp_check.setVisible(host)

    def set_error(self, msg: str) -> None:
        self.error_label.setText(msg)

    def set_busy(self, busy: bool) -> None:
        self.start_button.setDisabled(busy)
        self.start_button.setText("Starting..." if busy else "Start call")

    def _on_start(self) -> None:
        self.set_error("")
        host = self.host_btn.isChecked()
        device_index = self.device_combo.currentData()
        if device_index is None:
            device_index = -1

        try:
            if host:
                port = int(self.host_port.text().strip())
                cfg = CallConfig(
                    is_host=True,
                    device_index=int(device_index),
                    dest_port=port,
                    bind_port=port,
                    use_upnp=self.upnp_check.isChecked(),
                )
            else:
                ip = self.join_ip.text().strip()
                port = int(self.join_port.text().strip())
                if not ip:
                    self.set_error("Please enter the host address.")
                    return
                cfg = CallConfig(
                    is_host=False,
                    device_index=int(device_index),
                    dest_ip=ip,
                    dest_port=port,
                )
        except ValueError:
            self.set_error("Please enter a valid port number.")
            return

        cfg.mic_muted = not self.mic_check.isChecked()
        cfg.camera_enabled = self.camera_check.isChecked()
        self.set_busy(True)
        self.start_requested.emit(cfg)


# ---------------------------------------------------------------------------
# In-call page
# ---------------------------------------------------------------------------
class ControlButton(QPushButton):
    """A round-ish toggle button used in the call control bar."""

    def __init__(self, label: str, parent: Optional[QWidget] = None):
        super().__init__(label, parent)
        self.setCheckable(True)
        self.setFixedHeight(46)
        self.setMinimumWidth(120)
        self._restyle()
        self.toggled.connect(lambda _=False: self._restyle())

    def _restyle(self) -> None:
        if self.isChecked():
            # "active warning" state (muted / camera off).
            self.setStyleSheet(
                f"background-color: {DANGER}; color: white; border-radius: 23px;"
                f" font-weight: 600; padding: 0 18px;"
            )
        else:
            self.setStyleSheet(
                f"background-color: {SURFACE_2}; color: {TEXT}; border-radius: 23px;"
                f" font-weight: 600; padding: 0 18px;"
            )


class CallPage(QWidget):
    hangup_requested = Signal()
    mic_toggled = Signal(bool)      # True == muted
    camera_toggled = Signal(bool)   # True == enabled
    output_toggled = Signal(bool)   # True == muted

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._build()

    def _build(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 16, 16, 16)
        root.setSpacing(12)

        self.status_label = QLabel("Connecting...")
        self.status_label.setObjectName("Status")
        self.status_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        root.addWidget(self.status_label)

        # Video area: remote fills it, local is an overlaid picture-in-picture.
        self.video_area = QWidget()
        self.video_area.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.remote_video = VideoWidget("Waiting for video...", self.video_area)
        self.local_video = VideoWidget("Camera off", self.video_area)
        # Give the PiP a subtle floating shadow.
        pip_shadow = QGraphicsDropShadowEffect(blurRadius=24, xOffset=0, yOffset=6)
        pip_shadow.setColor(QColor(0, 0, 0, 180))
        self.local_video.setGraphicsEffect(pip_shadow)
        root.addWidget(self.video_area, 1)

        # Control bar.
        bar = QHBoxLayout()
        bar.setSpacing(12)
        bar.addStretch(1)

        self.mic_button = ControlButton("Mute mic")
        self.mic_button.toggled.connect(self._on_mic)
        self.camera_button = ControlButton("Stop camera")
        self.camera_button.toggled.connect(self._on_camera)
        self.output_button = ControlButton("Mute speaker")
        self.output_button.toggled.connect(self._on_output)

        self.hangup_button = QPushButton("Leave")
        self.hangup_button.setFixedHeight(46)
        self.hangup_button.setMinimumWidth(120)
        self.hangup_button.setStyleSheet(
            f"background-color: {DANGER}; color: white; border-radius: 23px;"
            f" font-weight: 700; padding: 0 22px;"
        )
        self.hangup_button.clicked.connect(self.hangup_requested.emit)

        bar.addWidget(self.mic_button)
        bar.addWidget(self.camera_button)
        bar.addWidget(self.output_button)
        bar.addWidget(self.hangup_button)
        bar.addStretch(1)
        root.addLayout(bar)

    # -- overlay layout -----------------------------------------------------
    def resizeEvent(self, event) -> None:  # noqa: N802
        w = self.video_area.width()
        h = self.video_area.height()
        self.remote_video.setGeometry(0, 0, w, h)

        pip_w = max(160, int(w * 0.24))
        pip_h = int(pip_w * 3 / 4)
        margin = 18
        self.local_video.setGeometry(w - pip_w - margin, h - pip_h - margin, pip_w, pip_h)
        self.local_video.raise_()
        super().resizeEvent(event)

    # -- state --------------------------------------------------------------
    def reset(self, camera_on: bool, mic_on: bool) -> None:
        self.remote_video.clear_frame()
        self.local_video.clear_frame()
        self.remote_video.set_placeholder("Waiting for video...")
        self.mic_button.blockSignals(True)
        self.camera_button.blockSignals(True)
        self.output_button.blockSignals(True)
        self.mic_button.setChecked(not mic_on)
        self.camera_button.setChecked(not camera_on)
        self.output_button.setChecked(False)
        self.mic_button.blockSignals(False)
        self.camera_button.blockSignals(False)
        self.output_button.blockSignals(False)
        self.local_video.set_placeholder("Camera off" if not camera_on else "Starting camera...")

    def set_status(self, text: str) -> None:
        self.status_label.setText(text)

    def set_local_frame(self, img: np.ndarray) -> None:
        if not self.camera_button.isChecked():
            self.local_video.set_frame(img)

    def set_remote_frame(self, img: np.ndarray) -> None:
        self.remote_video.set_frame(img)

    # -- handlers -----------------------------------------------------------
    def _on_mic(self, muted: bool) -> None:
        self.mic_button.setText("Unmute mic" if muted else "Mute mic")
        self.mic_toggled.emit(muted)

    def _on_camera(self, off: bool) -> None:
        self.camera_button.setText("Start camera" if off else "Stop camera")
        if off:
            self.local_video.clear_frame()
            self.local_video.set_placeholder("Camera off")
        self.camera_toggled.emit(not off)

    def _on_output(self, muted: bool) -> None:
        self.output_button.setText("Unmute speaker" if muted else "Mute speaker")
        self.output_toggled.emit(muted)


# ---------------------------------------------------------------------------
# Main window
# ---------------------------------------------------------------------------
class MainWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Audio Chat")
        self.resize(960, 640)
        self.setMinimumSize(720, 520)

        self.engine = CallEngine()
        self.signals = EngineSignals()
        self._wire_signals()

        self.stack = QStackedWidget()
        self.connect_page = ConnectPage()
        self.call_page = CallPage()
        self.stack.addWidget(self.connect_page)
        self.stack.addWidget(self.call_page)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.stack)

        self.connect_page.start_requested.connect(self._start_call)
        self.call_page.hangup_requested.connect(self._hangup)
        self.call_page.mic_toggled.connect(self.engine.set_mic_muted)
        self.call_page.camera_toggled.connect(self.engine.set_camera_enabled)
        self.call_page.output_toggled.connect(self.engine.set_output_muted)

    def _wire_signals(self) -> None:
        # Engine callbacks (worker thread) -> Qt signals (queued onto GUI thread).
        self.engine.on_local_frame = self.signals.local_frame.emit
        self.engine.on_remote_frame = self.signals.remote_frame.emit
        self.engine.on_status = self.signals.status.emit
        self.engine.on_connected = self.signals.connected.emit
        self.engine.on_error = self.signals.error.emit
        self.engine.on_stopped = self.signals.stopped.emit

        self.signals.local_frame.connect(self._on_local_frame)
        self.signals.remote_frame.connect(self._on_remote_frame)
        self.signals.status.connect(self._on_status)
        self.signals.connected.connect(self._on_connected)
        self.signals.error.connect(self._on_error)
        self.signals.stopped.connect(self._on_stopped)

    # -- call lifecycle -----------------------------------------------------
    def _start_call(self, cfg: CallConfig) -> None:
        self.call_page.reset(camera_on=cfg.camera_enabled, mic_on=not cfg.mic_muted)
        self.call_page.set_status("Starting...")
        try:
            self.engine.start(cfg)
        except Exception as e:
            self.connect_page.set_busy(False)
            self.connect_page.set_error(str(e))
            return
        self.stack.setCurrentWidget(self.call_page)

    def _hangup(self) -> None:
        self.engine.stop()
        # _on_stopped will return us to the connect page once the engine winds down.
        self.call_page.set_status("Leaving...")

    # -- signal slots (GUI thread) -----------------------------------------
    def _on_local_frame(self, img) -> None:
        self.call_page.set_local_frame(img)

    def _on_remote_frame(self, img) -> None:
        self.call_page.set_remote_frame(img)

    def _on_status(self, text: str) -> None:
        if self.stack.currentWidget() is self.call_page:
            self.call_page.set_status(text)

    def _on_connected(self) -> None:
        self.call_page.set_status("Connected")

    def _on_error(self, msg: str) -> None:
        if self.stack.currentWidget() is self.connect_page:
            self.connect_page.set_busy(False)
            self.connect_page.set_error(msg)
        else:
            QMessageBox.warning(self, "Call error", msg)

    def _on_stopped(self) -> None:
        self.connect_page.set_busy(False)
        self.stack.setCurrentWidget(self.connect_page)

    def closeEvent(self, event) -> None:  # noqa: N802
        try:
            self.engine.stop()
        except Exception:
            pass
        super().closeEvent(event)


def run_gui() -> int:
    app = QApplication(sys.argv)
    app.setStyleSheet(STYLESHEET)
    app.setApplicationName("Audio Chat")
    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(run_gui())
