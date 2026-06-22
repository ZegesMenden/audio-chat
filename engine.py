"""Core audio/video chat engine.

This module contains all of the device, networking, audio and video plumbing
for the peer-to-peer chat. It is intentionally free of any GUI code: the
:class:`CallEngine` runs the asyncio event loop on a background thread and
communicates with the outside world purely through callbacks, so it can be
driven by a Qt GUI, a CLI, or tests.
"""

from __future__ import annotations

import asyncio
import socket
import threading
import time
import queue
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Deque, Optional, Tuple

import numpy as np
from loguru import logger

from pvrecorder import PvRecorder
import sounddevice as sd
import cv2

try:
    import miniupnpc  # type: ignore
except Exception:  # pragma: no cover
    miniupnpc = None


# ---------------------------------------------------------------------------
# Device helpers
# ---------------------------------------------------------------------------
def list_audio_devices() -> list[str]:
    """Return the names of the available capture devices."""
    try:
        return list(PvRecorder.get_available_devices())
    except Exception as e:  # pragma: no cover - depends on host audio stack
        logger.error(f"Failed to enumerate audio devices: {e}")
        return []


def devname_from_index(index: int) -> str:
    devices = list_audio_devices()
    if 0 <= index < len(devices):
        return devices[index]
    return f"Invalid device index: {index}"


def local_ip_address() -> str:
    """Best-effort discovery of the LAN IP address."""
    try:
        # Connecting a UDP socket doesn't send anything but picks the right NIC.
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
        finally:
            s.close()
    except Exception:
        try:
            return socket.gethostbyname(socket.gethostname())
        except Exception:
            return "127.0.0.1"


# ---------------------------------------------------------------------------
# UPnP port mapping
# ---------------------------------------------------------------------------
class UpnpPortMapping:
    def __init__(self, external_port: int, internal_port: int, protocol: str = "TCP", description: str = "audio-chat"):
        self._external_port = int(external_port)
        self._internal_port = int(internal_port)
        self._protocol = protocol
        self._description = description
        self._upnp = None
        self._internal_ip = None

    def open(self) -> None:
        if miniupnpc is None:
            raise RuntimeError("miniupnpc is not installed. Install with: pip install miniupnpc")

        u = miniupnpc.UPnP()
        u.discoverdelay = 200
        n = u.discover()
        if n <= 0:
            raise RuntimeError("No UPnP devices discovered")
        u.selectigd()

        internal_ip = getattr(u, "lanaddr", None)
        if not internal_ip:
            raise RuntimeError("UPnP device did not report a LAN address")

        # Lease duration of 0 usually means "permanent" until router reboot.
        ok = u.addportmapping(
            self._external_port,
            self._protocol,
            internal_ip,
            self._internal_port,
            self._description,
            "",
            0,
        )

        self._upnp = u
        self._internal_ip = internal_ip
        try:
            ext_ip = u.externalipaddress()
        except Exception:
            ext_ip = "<unknown>"

        if not ok:
            raise RuntimeError("UPnP addportmapping() failed")

        logger.info(
            f"UPnP mapping added: {ext_ip}:{self._external_port} -> {internal_ip}:{self._internal_port} ({self._protocol})"
        )

    def close(self) -> None:
        if self._upnp is None:
            return
        try:
            self._upnp.deleteportmapping(self._external_port, self._protocol)
            logger.info(f"UPnP mapping removed: {self._external_port}/{self._protocol}")
        except Exception as e:
            logger.warning(f"Failed to remove UPnP mapping: {e}")
        finally:
            self._upnp = None
            self._internal_ip = None


# ---------------------------------------------------------------------------
# Microphone capture
# ---------------------------------------------------------------------------
class micInterface():

    def __init__(self, device_index: int = -1):
        self.__device_index = device_index
        self.__recorder = None

    def init(self, frame_length: int = 512):
        try:
            self.__recorder = PvRecorder(device_index=self.__device_index, frame_length=frame_length)
            self.start()
            logger.info(f"Recorder started using device {devname_from_index(self.__device_index)}.")
        except Exception as e:
            logger.error(f"Failed to start recorder: {e}")
            self.__recorder = None
            raise e

    def getData(self) -> list[int]:
        if self.__recorder == None:
            raise RuntimeError(f"Cannot read from micInterface when recorder is None!")
        if not self.__recorder.is_recording:
            self.__recorder.start()
        return self.__recorder.read()

    def stop(self):
        if self.__recorder == None:
            raise RuntimeError(f"Cannot stop micInterface when recorder is None!")
        self.__recorder.stop()

    def start(self):
        if self.__recorder == None:
            raise RuntimeError(f"Cannot stop micInterface when recorder is None!")
        self.__recorder.start()

    def sampleRate(self):
        if self.__recorder == None:
            raise RuntimeError(f"Cannot stop micInterface when recorder is None!")
        return self.__recorder.sample_rate

    def __del__(self):
        if self.__recorder is not None:
            self.__recorder.stop()
            self.__recorder.delete()
            logger.info("Recorder stopped and deleted.")


# ---------------------------------------------------------------------------
# Camera capture
# ---------------------------------------------------------------------------
class cameraInterface():

    def __init__(
        self,
        camera_index: int = 0,
        *,
        buffer_size: int = 4,
        api_preference: int | None = None,
        requested_width: int | None = None,
        requested_height: int | None = None,
        requested_fps: int | None = None,
        auto_start: bool = True,
        color: str = "bgr",
    ) -> None:
        if buffer_size <= 0:
            raise ValueError("buffer_size must be > 0")

        self.__camera_index = int(camera_index)
        self.__api_preference = api_preference
        self.__requested_width = requested_width
        self.__requested_height = requested_height
        self.__requested_fps = requested_fps

        self.__color = color.lower()
        if self.__color not in {"bgr", "rgb"}:
            raise ValueError("color must be 'bgr' or 'rgb'")

        self.__camera: cv2.VideoCapture | None = None
        self.__frames: Deque[np.ndarray] = deque(maxlen=int(buffer_size))

        self.__first_frame_event = threading.Event()

        self.__lock = threading.Lock()
        self.__stop_event = threading.Event()
        self.__thread: threading.Thread | None = None

        if auto_start:
            self.open()

    def open(self) -> None:
        if self.__camera is not None:
            return

        # Windows tends to work better with DirectShow; allow override.
        if self.__api_preference is None:
            cap = cv2.VideoCapture(self.__camera_index, cv2.CAP_DSHOW)
        else:
            cap = cv2.VideoCapture(self.__camera_index, int(self.__api_preference))

        if not cap.isOpened():
            cap.release()
            raise RuntimeError(f"Failed to open camera index {self.__camera_index}")

        if self.__requested_width is not None:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(self.__requested_width))
        if self.__requested_height is not None:
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(self.__requested_height))
        if self.__requested_fps is not None:
            cap.set(cv2.CAP_PROP_FPS, int(self.__requested_fps))

        self.__camera = cap
        self.__stop_event.clear()
        self.__thread = threading.Thread(target=self.__capture_loop, name="cameraInterface", daemon=True)
        self.__thread.start()

    def close(self) -> None:
        self.__stop_event.set()
        self.__first_frame_event.clear()

        t = self.__thread
        if t is not None and t.is_alive():
            t.join(timeout=1.5)
        self.__thread = None

        cam = self.__camera
        self.__camera = None
        if cam is not None:
            try:
                cam.release()
            except Exception:
                pass

        with self.__lock:
            self.__frames.clear()

    @property
    def is_open(self) -> bool:
        cam = self.__camera
        return bool(cam is not None and cam.isOpened())

    def get_latest(self, *, copy: bool = True, color: str | None = None) -> np.ndarray:
        with self.__lock:
            if not self.__frames:
                raise RuntimeError("No camera frames available yet")
            frame = self.__frames[-1]

        out = frame.copy() if copy else frame
        return self.__convert_color(out, color=color)

    def get_buffer(self, *, copy: bool = True, color: str | None = None) -> list[np.ndarray]:
        with self.__lock:
            frames = list(self.__frames)
        if copy:
            frames = [f.copy() for f in frames]
        if color is None and self.__color == "bgr":
            return frames
        return [self.__convert_color(f, color=color) for f in frames]

    def wait_for_frame(self, timeout: float | None = None) -> bool:
        return self.__first_frame_event.wait(timeout=timeout)

    def get_frame(
        self,
        width: int,
        height: int,
        *,
        copy: bool = True,
        interpolation: int = cv2.INTER_AREA,
        color: str | None = None,
    ) -> np.ndarray:
        if width <= 0 or height <= 0:
            raise ValueError("width and height must be > 0")

        frame = self.get_latest(copy=copy, color=None)
        h, w = frame.shape[:2]
        if (w, h) != (int(width), int(height)):
            frame = cv2.resize(frame, (int(width), int(height)), interpolation=interpolation)

        return self.__convert_color(frame, color=color)

    def get_frame_like(
        self,
        shape: Tuple[int, int],
        *,
        copy: bool = True,
        interpolation: int = cv2.INTER_AREA,
        color: str | None = None,
    ) -> np.ndarray:
        height, width = int(shape[0]), int(shape[1])
        return self.get_frame(width=width, height=height, copy=copy, interpolation=interpolation, color=color)

    def __convert_color(self, frame: np.ndarray, *, color: str | None) -> np.ndarray:
        target = (color or self.__color).lower()
        if target not in {"bgr", "rgb"}:
            raise ValueError("color must be 'bgr' or 'rgb'")
        if target == "bgr":
            return frame
        # OpenCV produces BGR by default.
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    def __capture_loop(self) -> None:
        last_warn = 0.0
        while not self.__stop_event.is_set():
            cam = self.__camera
            if cam is None:
                break

            ok, frame = cam.read()
            if not ok or frame is None:
                now = time.time()
                if now - last_warn > 2.0:
                    logger.warning("Camera read failed; retrying")
                    last_warn = now
                time.sleep(0.01)
                continue

            with self.__lock:
                self.__frames.append(frame)
                self.__first_frame_event.set()

    def __enter__(self):
        self.open()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Network transport
# ---------------------------------------------------------------------------
class webWrapper:

    def __init__(self, ip, port, isHost, bind_ip: str = "0.0.0.0", bind_port: int | None = None):

        self.__ip = ip
        self.__port = port
        self.__is_host = isHost
        self.__bind_ip = bind_ip
        self.__bind_port = int(bind_port) if bind_port is not None else int(port)

        # Stream transport is byte-oriented; we frame messages so RX can reconstruct
        # message boundaries without depending on TCP chunk boundaries.
        # We multiplex audio + video within the same framed stream.
        self.__rx_audio: asyncio.Queue[bytes] = asyncio.Queue(maxsize=24)
        self.__rx_video: asyncio.Queue[bytes] = asyncio.Queue(maxsize=2)

        # Keep audio prioritized over video to avoid latency spikes.
        self.__tx_audio: asyncio.Queue[bytes] = asyncio.Queue(maxsize=24)
        self.__tx_video: asyncio.Queue[bytes] = asyncio.Queue(maxsize=2)
        self.__rx_buf = bytearray()

        self.__connected = asyncio.Event()
        self.__disconnected = asyncio.Event()

        self.__reader: asyncio.StreamReader|None = None
        self.__writer: asyncio.StreamWriter|None = None

        self.__server = None

        self.__connectionLoopTask: asyncio.Task|None = None

        # Message type byte inside the framed payload.
        self.__KIND_AUDIO = 1
        self.__KIND_VIDEO = 2

    def __connection_cb(self, reader, writer):
        addr = writer.get_extra_info('peername')
        # Only enforce an allow-list if an IP was provided.
        if self.__ip and addr[0] != self.__ip:
            logger.warning(f"Rejecting invalid client from {addr[0]}:{addr[1]}")
            writer.close()
            return
        logger.info(f"Client connected from {addr[0]}:{addr[1]}")
        self.__reader: asyncio.StreamReader = reader
        self.__writer: asyncio.StreamWriter = writer

        # Reduce latency for small audio frames.
        try:
            sock = writer.get_extra_info("socket")
            if sock is not None:
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except Exception:
            pass

        self.__server.close()
        self.__connected.set()

        if self.__connectionLoopTask is not None:
            self.__connectionLoopTask.cancel()
        self.__connectionLoopTask = asyncio.create_task(self.__connectionLoop())

    async def __connectionLoop(self):
        while True:
            if self.__writer and not self.__writer.is_closing():
                # TX: drain audio first (low-latency), then send at most one video frame per tick.
                for _ in range(10):
                    try:
                        payload = self.__tx_audio.get_nowait()
                    except asyncio.QueueEmpty:
                        break
                    header = len(payload).to_bytes(4, byteorder="big", signed=False)
                    self.__writer.write(header + payload)

                try:
                    payload = self.__tx_video.get_nowait()
                except asyncio.QueueEmpty:
                    payload = None
                if payload is not None:
                    header = len(payload).to_bytes(4, byteorder="big", signed=False)
                    self.__writer.write(header + payload)
                await self.__writer.drain()

            if self.__reader:
                try:
                    data = await asyncio.wait_for(self.__reader.read(4096), timeout=0.05)
                except asyncio.TimeoutError:
                    data = b""

                if data == b"":
                    # Distinguish "nothing arrived this tick" from a real peer hangup.
                    if self.__reader.at_eof() or (self.__writer and self.__writer.is_closing()):
                        logger.info("Peer connection closed")
                        self.__disconnected.set()
                        break
                else:
                    # RX: accumulate and extract length-prefixed frames.
                    self.__rx_buf.extend(data)
                    while True:
                        if len(self.__rx_buf) < 4:
                            break
                        n = int.from_bytes(self.__rx_buf[0:4], byteorder="big", signed=False)
                        if n <= 0:
                            # Drop invalid header.
                            del self.__rx_buf[:4]
                            continue
                        if len(self.__rx_buf) < 4 + n:
                            break
                        payload = bytes(self.__rx_buf[4:4 + n])
                        del self.__rx_buf[:4 + n]
                        kind, body = self.__decode_typed_payload(payload)
                        if kind == self.__KIND_AUDIO:
                            self.__put_drop_oldest(self.__rx_audio, body)
                        elif kind == self.__KIND_VIDEO:
                            self.__put_drop_oldest(self.__rx_video, body)
                        else:
                            # Unknown kind; drop.
                            pass

            await asyncio.sleep(0.001)

    async def aconnect(self):
        logger.info("Connecting...")
        if self.__is_host:
            logger.info(f"Host bind: {self.__bind_ip}:{self.__bind_port}")
            self.__server = await asyncio.start_server(self.__connection_cb, self.__bind_ip, self.__bind_port)
            await self.__server.start_serving()
        else:
            self.__reader, self.__writer = await asyncio.open_connection(self.__ip, int(self.__port))
            # Reduce latency for small audio frames.
            try:
                sock = self.__writer.get_extra_info("socket") if self.__writer is not None else None
                if sock is not None:
                    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except Exception:
                pass
            self.__connected.set()
            if self.__connectionLoopTask is not None:
                self.__connectionLoopTask.cancel()
            self.__connectionLoopTask = asyncio.create_task(self.__connectionLoop())

    async def aclose(self):
        self.__connected.clear()
        self.__disconnected.set()
        if self.__connectionLoopTask is not None:
            self.__connectionLoopTask.cancel()
            try:
                await self.__connectionLoopTask
            except asyncio.CancelledError:
                pass
            self.__connectionLoopTask = None

        if self.__writer is not None:
            try:
                self.__writer.close()
                await self.__writer.wait_closed()
            except Exception:
                pass
            self.__writer = None
            self.__reader = None

        if self.__server is not None:
            try:
                self.__server.close()
                await self.__server.wait_closed()
            except Exception:
                pass
            self.__server = None

    async def wait_connected(self) -> None:
        await self.__connected.wait()

    async def wait_disconnected(self) -> None:
        await self.__disconnected.wait()

    def __encode_typed_payload(self, kind: int, body: bytes) -> bytes:
        if kind not in (self.__KIND_AUDIO, self.__KIND_VIDEO):
            raise ValueError("invalid message kind")
        if not isinstance(body, (bytes, bytearray, memoryview)):
            raise TypeError("body must be bytes-like")
        b = bytes(body)
        return bytes([kind]) + b

    def __decode_typed_payload(self, payload: bytes) -> tuple[int, bytes]:
        if not payload:
            return 0, b""
        kind = payload[0]
        return kind, payload[1:]

    def __put_drop_oldest(self, q: asyncio.Queue[bytes], item: bytes) -> None:
        try:
            q.put_nowait(item)
        except asyncio.QueueFull:
            try:
                _ = q.get_nowait()
            except asyncio.QueueEmpty:
                pass
            try:
                q.put_nowait(item)
            except asyncio.QueueFull:
                pass

    async def asend_audio(self, pcm: bytes) -> None:
        await self.wait_connected()
        payload = self.__encode_typed_payload(self.__KIND_AUDIO, pcm)
        self.__put_drop_oldest(self.__tx_audio, payload)

    async def asend_video(self, encoded_frame: bytes) -> None:
        await self.wait_connected()
        payload = self.__encode_typed_payload(self.__KIND_VIDEO, encoded_frame)
        self.__put_drop_oldest(self.__tx_video, payload)

    async def arecv_audio(self) -> bytes:
        await self.wait_connected()
        return await self.__rx_audio.get()

    async def arecv_video(self) -> bytes:
        await self.wait_connected()
        return await self.__rx_video.get()

    def __del__(self):
        try:
            if self.__connectionLoopTask is not None:
                self.__connectionLoopTask.cancel()
            if self.__writer is not None:
                self.__writer.close()
            if self.__server is not None:
                self.__server.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# High-level call engine
# ---------------------------------------------------------------------------
@dataclass
class CallConfig:
    """Everything needed to start a call."""
    is_host: bool
    device_index: int
    dest_ip: str = ""
    dest_port: int = -1
    bind_ip: str = "0.0.0.0"
    bind_port: Optional[int] = None
    use_upnp: bool = False
    output_muted: bool = False
    mic_muted: bool = False
    camera_enabled: bool = True
    video_width: int = 320
    video_height: int = 240


class CallEngine:
    """Runs a call on a background thread and reports events via callbacks.

    All callbacks are invoked from the engine's worker thread, so consumers
    (e.g. a Qt GUI) are responsible for marshalling onto their own thread.
    Every callback is optional.
    """

    def __init__(self) -> None:
        # Event callbacks (set by the consumer before calling start()).
        self.on_local_frame: Optional[Callable[[np.ndarray], None]] = None
        self.on_remote_frame: Optional[Callable[[np.ndarray], None]] = None
        self.on_status: Optional[Callable[[str], None]] = None
        self.on_connected: Optional[Callable[[], None]] = None
        self.on_error: Optional[Callable[[str], None]] = None
        self.on_stopped: Optional[Callable[[], None]] = None

        self._thread: Optional[threading.Thread] = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._stop_event: Optional[asyncio.Event] = None
        self._config: Optional[CallConfig] = None
        self._running = False

        # Runtime toggles (plain bools, atomic enough for our read/write pattern).
        self._output_muted = False
        self._mic_muted = False
        self._camera_enabled = True
        self._video_available = False

    # -- public control ----------------------------------------------------
    @property
    def is_running(self) -> bool:
        return self._running

    def start(self, config: CallConfig) -> None:
        if self._running:
            raise RuntimeError("CallEngine is already running")
        self._config = config
        self._output_muted = config.output_muted
        self._mic_muted = config.mic_muted
        self._camera_enabled = config.camera_enabled
        self._running = True
        self._thread = threading.Thread(target=self._thread_main, name="CallEngine", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        loop = self._loop
        ev = self._stop_event
        if loop is not None and ev is not None:
            loop.call_soon_threadsafe(ev.set)

    def set_output_muted(self, value: bool) -> None:
        self._output_muted = bool(value)

    def set_mic_muted(self, value: bool) -> None:
        self._mic_muted = bool(value)

    def set_camera_enabled(self, value: bool) -> None:
        self._camera_enabled = bool(value)

    @property
    def video_available(self) -> bool:
        return self._video_available

    # -- callback helpers ---------------------------------------------------
    def _status(self, msg: str) -> None:
        logger.info(msg)
        if self.on_status:
            try:
                self.on_status(msg)
            except Exception:
                logger.exception("on_status callback failed")

    def _error(self, msg: str) -> None:
        logger.error(msg)
        if self.on_error:
            try:
                self.on_error(msg)
            except Exception:
                logger.exception("on_error callback failed")

    def _fire(self, cb: Optional[Callable]) -> None:
        if cb:
            try:
                cb()
            except Exception:
                logger.exception("callback failed")

    # -- worker -------------------------------------------------------------
    def _thread_main(self) -> None:
        try:
            asyncio.run(self._run_app())
        except Exception as e:
            logger.exception("Call engine crashed")
            self._error(str(e))
        finally:
            self._running = False
            self._loop = None
            self._stop_event = None
            self._fire(self.on_stopped)

    async def _run_app(self) -> None:
        cfg = self._config
        assert cfg is not None

        self._loop = asyncio.get_running_loop()
        self._stop_event = asyncio.Event()
        stop_event = self._stop_event

        effective_bind_port = cfg.bind_port
        if cfg.is_host and effective_bind_port is None:
            effective_bind_port = cfg.dest_port if cfg.dest_port != -1 else None

        upnp_mapping = None
        if cfg.is_host and cfg.use_upnp:
            external_port = int(cfg.dest_port if cfg.dest_port != -1 else effective_bind_port)
            internal_port = int(effective_bind_port)
            upnp_mapping = UpnpPortMapping(external_port=external_port, internal_port=internal_port)
            try:
                upnp_mapping.open()
            except Exception as e:
                self._status(f"UPnP setup failed (continuing without it): {e}")
                upnp_mapping = None

        network = webWrapper(cfg.dest_ip, cfg.dest_port, cfg.is_host, bind_ip=cfg.bind_ip, bind_port=effective_bind_port)

        if cfg.is_host:
            port = effective_bind_port if effective_bind_port is not None else cfg.dest_port
            self._status(f"Waiting for a peer to connect on port {port}...")
        else:
            self._status(f"Connecting to {cfg.dest_ip}:{cfg.dest_port}...")

        await network.aconnect()

        # Microphone.
        mic = micInterface(device_index=cfg.device_index)
        mic.init()

        # Video: initialize camera (best-effort). Always JPEG compress for bandwidth.
        cam = None
        video_requested = bool(cfg.video_width > 0 and cfg.video_height > 0)
        video_send_enabled = False
        frame_lock = threading.Lock()

        if video_requested:
            try:
                cam = cameraInterface(requested_width=int(cfg.video_width), requested_height=int(cfg.video_height), buffer_size=2)
                if cam.wait_for_frame(timeout=2.0):
                    video_send_enabled = True
                    self._video_available = True
                    self._status(f"Video enabled: {cfg.video_width}x{cfg.video_height}")
                else:
                    self._status("Camera opened but no frames arrived; disabling video")
                    cam.close()
                    cam = None
            except Exception as e:
                self._status(f"No camera; continuing audio-only: {e}")
                cam = None
                video_send_enabled = False

        frame_length = 512
        bytes_per_frame = frame_length * 2  # int16 mono
        playback_target_frames = 3
        playback_q: queue.Queue[bytes] = queue.Queue(maxsize=12)

        stream = None
        try:
            def callback(outdata, frames, time_info, status):
                try:
                    chunk = playback_q.get_nowait()
                except queue.Empty:
                    chunk = b""

                needed = frames * 2
                if len(chunk) < needed:
                    chunk = chunk + b"\x00" * (needed - len(chunk))
                elif len(chunk) > needed:
                    chunk = chunk[:needed]

                samples = np.frombuffer(chunk, dtype=np.int16)
                outdata[:, 0] = samples

            stream = sd.OutputStream(
                samplerate=mic.sampleRate(),
                channels=1,
                dtype="int16",
                blocksize=frame_length,
                latency="low",
                callback=callback,
            )
            stream.start()
        except Exception as e:
            self._status(f"Audio output unavailable: {e}")
            stream = None

        try:
            async def watch_connection() -> None:
                await network.wait_connected()
                self._status("Connected")
                self._fire(self.on_connected)

            async def watch_disconnect() -> None:
                await network.wait_disconnected()
                if not stop_event.is_set():
                    self._status("Peer disconnected")
                    stop_event.set()

            async def capture_and_send() -> None:
                while not stop_event.is_set():
                    frame = await asyncio.to_thread(mic.getData)
                    if self._mic_muted:
                        pcm = b"\x00" * bytes_per_frame
                    else:
                        pcm = np.asarray(frame, dtype=np.int16).tobytes()
                        if len(pcm) != bytes_per_frame:
                            pcm = pcm[:bytes_per_frame].ljust(bytes_per_frame, b"\x00")
                    await network.asend_audio(pcm)

            async def recv_and_buffer() -> None:
                while not stop_event.is_set():
                    try:
                        pcm = await asyncio.wait_for(network.arecv_audio(), timeout=0.1)
                    except asyncio.TimeoutError:
                        continue
                    if len(pcm) != bytes_per_frame:
                        pcm = pcm[:bytes_per_frame].ljust(bytes_per_frame, b"\x00")
                    if self._output_muted or stream is None:
                        continue
                    while playback_q.qsize() > playback_target_frames:
                        try:
                            _ = playback_q.get_nowait()
                        except queue.Empty:
                            break
                    try:
                        playback_q.put_nowait(pcm)
                    except queue.Full:
                        try:
                            _ = playback_q.get_nowait()
                        except queue.Empty:
                            pass
                        try:
                            playback_q.put_nowait(pcm)
                        except queue.Full:
                            pass

            async def capture_video_and_send() -> None:
                if not video_send_enabled or cam is None:
                    return
                target_fps = 15.0
                frame_interval = 1.0 / target_fps
                jpeg_quality = 70

                next_t = time.monotonic()
                while not stop_event.is_set():
                    now = time.monotonic()
                    if now < next_t:
                        await asyncio.sleep(next_t - now)
                    next_t = max(next_t + frame_interval, time.monotonic())

                    if not self._camera_enabled:
                        continue

                    img = cam.get_frame(int(cfg.video_width), int(cfg.video_height), copy=True, color="bgr")

                    if self.on_local_frame:
                        try:
                            self.on_local_frame(img)
                        except Exception:
                            logger.exception("on_local_frame callback failed")

                    ok, buf = cv2.imencode('.jpg', img, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)])
                    if not ok:
                        continue
                    await network.asend_video(buf.tobytes())

            async def recv_video_and_decode() -> None:
                if not video_requested:
                    return
                while not stop_event.is_set():
                    try:
                        jpg = await asyncio.wait_for(network.arecv_video(), timeout=0.1)
                    except asyncio.TimeoutError:
                        continue
                    arr = np.frombuffer(jpg, dtype=np.uint8)
                    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                    if img is None:
                        continue
                    if self.on_remote_frame:
                        try:
                            self.on_remote_frame(img)
                        except Exception:
                            logger.exception("on_remote_frame callback failed")

            async def watch_stop() -> None:
                await stop_event.wait()

            tasks: list[asyncio.Task] = [
                asyncio.create_task(watch_connection()),
                asyncio.create_task(watch_disconnect()),
                asyncio.create_task(capture_and_send()),
                asyncio.create_task(recv_and_buffer()),
                asyncio.create_task(watch_stop()),
            ]
            if video_requested:
                tasks.append(asyncio.create_task(recv_video_and_decode()))
            if video_send_enabled:
                tasks.append(asyncio.create_task(capture_video_and_send()))

            done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            stop_event.set()
            for t in pending:
                t.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
            for t in done:
                if t.cancelled():
                    continue
                exc = t.exception()
                if exc is not None and not isinstance(exc, asyncio.CancelledError):
                    raise exc
        finally:
            if stream is not None:
                try:
                    stream.stop()
                    stream.close()
                except Exception:
                    pass
            if cam is not None:
                try:
                    cam.close()
                except Exception:
                    pass
            try:
                mic.stop()
            except Exception:
                pass
            await network.aclose()
            if upnp_mapping is not None:
                upnp_mapping.close()
