from pvrecorder import PvRecorder
import click
from loguru import logger
import asyncio
import numpy as np
import socket
import io
import wave
import time
import sounddevice as sd
import queue
import cv2
import threading
from collections import deque
from typing import Deque, Optional, Tuple

try:
    import miniupnpc  # type: ignore
except Exception:  # pragma: no cover
    miniupnpc = None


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

def list_audio_devices():
    print("Available audio devices:")
    devices = PvRecorder.get_available_devices()
    for index, device in enumerate(devices):
        print(f"\tDevice Index: [{index}], Device Name:\t{device}")

def devname_from_index(index: int) -> str:
    devices = PvRecorder.get_available_devices()
    if 0 <= index < len(devices):
        return devices[index]
    else:
        return f"Invalid device index: {index}"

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
        """Return the most recent frame as a NumPy array.

        Raises RuntimeError if no frame has been captured yet.
        """
        with self.__lock:
            if not self.__frames:
                raise RuntimeError("No camera frames available yet")
            frame = self.__frames[-1]

        out = frame.copy() if copy else frame
        return self.__convert_color(out, color=color)

    def get_buffer(self, *, copy: bool = True, color: str | None = None) -> list[np.ndarray]:
        """Return a snapshot list of the current buffered frames (oldest -> newest)."""
        with self.__lock:
            frames = list(self.__frames)
        if copy:
            frames = [f.copy() for f in frames]
        if color is None and self.__color == "bgr":
            return frames
        return [self.__convert_color(f, color=color) for f in frames]

    def wait_for_frame(self, timeout: float | None = None) -> bool:
        """Block until at least one frame has been captured.

        Returns True if a frame arrived, False on timeout.
        """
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
        """Return the most recent frame resized to (width, height) as a NumPy array."""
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
        """Return the most recent frame resized to (height, width)."""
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
            print(f"Rejecting invalid client from {addr[0]}:{addr[1]}")
            writer.close()
            return
        print(f"Client connected from {addr[0]}:{addr[1]}")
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
                    if self.__writer and self.__writer.is_closing():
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
        print("connecting!")
        if self.__is_host:
            print(f"Host bind: {self.__bind_ip}:{self.__bind_port}")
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

@click.command()
@click.option('--device-index', default=-1, type=int, help='Index of the audio device to use.')
@click.option('--dest-ip', default="", type=str, help='IP of the target device')
@click.option('--dest-port', default=-1, type=int, help='Port of the target device')
@click.option('--bind-ip', default="0.0.0.0", type=str, help='(Host mode) IP/interface to bind to. Use 127.0.0.1 for same-machine.')
@click.option('--bind-port', default=-1, type=int, help='(Host mode) Port to bind to (defaults to --dest-port)')
@click.option('--upnp', is_flag=True, help='(Host mode) Try to open the port automatically via UPnP (miniupnpc)')
@click.option('--host', '-H', is_flag=True, help='Run as host (server mode)')
@click.option('--mute', '-M', is_flag=True, help='mute audio output')
@click.option('--video-width', default=320, type=int, show_default=True, help='Transmit video width (pixels)')
@click.option('--video-height', default=240, type=int, show_default=True, help='Transmit video height (pixels)')
def main(device_index, dest_ip, dest_port, bind_ip, bind_port, upnp, host, mute, video_width, video_height):

    logger.info(f"Current IP address: {socket.gethostbyname(socket.gethostname())}")

    if device_index == -1:
        logger.error("No audio device index provided. Please consult the list of available devices below and choose the appropriate index:")
        list_audio_devices()
        return

    try:
        mic = micInterface(device_index=device_index)
        mic.init()
    except Exception as e:
        logger.error(f"Failed to start recorder: {e}")
        return

    if host:
        if dest_port == -1 and bind_port == -1:
            raise click.UsageError("Host mode requires --dest-port or --bind-port")
    else:
        if not dest_ip or dest_port == -1:
            raise click.UsageError("Client mode requires --dest-ip and --dest-port")

    async def run_app() -> None:
        effective_bind_port = None if bind_port == -1 else bind_port
        if host and effective_bind_port is None:
            effective_bind_port = dest_port

        upnp_mapping = None
        if host and upnp:
            # Map the external dest_port (or bind_port override) to the local bind port.
            external_port = int(dest_port if dest_port != -1 else effective_bind_port)
            internal_port = int(effective_bind_port)
            upnp_mapping = UpnpPortMapping(external_port=external_port, internal_port=internal_port)
            try:
                upnp_mapping.open()
            except Exception as e:
                logger.warning(f"UPnP setup failed (continuing without it): {e}")
                upnp_mapping = None

        networkInterface = webWrapper(dest_ip, dest_port, host, bind_ip=bind_ip, bind_port=effective_bind_port)
        await networkInterface.aconnect()

        # Video: initialize camera (best-effort). Always JPEG compress for bandwidth.
        cam = None
        video_requested = bool(video_width > 0 and video_height > 0)
        video_send_enabled = False
        local_frame: np.ndarray | None = None
        remote_frame: np.ndarray | None = None
        frame_lock = threading.Lock()

        if video_requested:
            try:
                cam = cameraInterface(requested_width=int(video_width), requested_height=int(video_height), buffer_size=2)
                if cam.wait_for_frame(timeout=2.0):
                    video_send_enabled = True
                    logger.info(f"Video enabled: {video_width}x{video_height} JPEG")
                else:
                    logger.warning("Camera opened but no frames arrived; disabling video")
                    cam.close()
                    cam = None
            except Exception as e:
                logger.warning(f"Failed to start camera; continuing without video: {e}")
                cam = None
                video_send_enabled = False

        frame_length = 512
        bytes_per_frame = frame_length * 2  # int16 mono

        # Target a small amount of audio queued for playback to avoid "seconds" of delay.
        # Each frame is ~32 ms at 16 kHz.
        playback_target_frames = 3

        # Thread-safe jitter buffer for audio output (sounddevice callback is not async).
        playback_q: queue.Queue[bytes] = queue.Queue(maxsize=12)

        stream = None
        if not mute:
            def callback(outdata, frames, time_info, status):
                try:
                    chunk = playback_q.get_nowait()
                except queue.Empty:
                    chunk = b""

                # Ensure we output exactly 'frames' samples.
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

        try:
            stop_event = asyncio.Event()

            async def capture_and_send() -> None:
                while not stop_event.is_set():
                    # PvRecorder.read() is blocking; don't stall the asyncio loop.
                    frame = await asyncio.to_thread(mic.getData)
                    pcm = np.asarray(frame, dtype=np.int16).tobytes()
                    # Send fixed-size blocks to keep playback stable.
                    if len(pcm) != bytes_per_frame:
                        pcm = pcm[:bytes_per_frame].ljust(bytes_per_frame, b"\x00")
                    await networkInterface.asend_audio(pcm)

            async def recv_and_buffer() -> None:
                while not stop_event.is_set():
                    try:
                        pcm = await asyncio.wait_for(networkInterface.arecv_audio(), timeout=0.1)
                    except asyncio.TimeoutError:
                        continue
                    if len(pcm) != bytes_per_frame:
                        # Keep output stream happy even if framing changes.
                        pcm = pcm[:bytes_per_frame].ljust(bytes_per_frame, b"\x00")
                    if not mute:
                        # If we're building up too much delay, drop old audio first.
                        # queue.Queue.qsize() is approximate but good enough here.
                        while playback_q.qsize() > playback_target_frames:
                            try:
                                _ = playback_q.get_nowait()
                            except queue.Empty:
                                break
                        try:
                            playback_q.put_nowait(pcm)
                        except queue.Full:
                            # Drop oldest audio to reduce latency.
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
                nonlocal local_frame
                # Conservative default; avoids swamping audio.
                target_fps = 15.0
                frame_interval = 1.0 / target_fps
                jpeg_quality = 70

                next_t = time.monotonic()
                while not stop_event.is_set():
                    now = time.monotonic()
                    if now < next_t:
                        await asyncio.sleep(next_t - now)
                    next_t = max(next_t + frame_interval, time.monotonic())

                    img = cam.get_frame(int(video_width), int(video_height), copy=True, color="bgr")
                    ok, buf = cv2.imencode('.jpg', img, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)])
                    if not ok:
                        continue
                    jpg = buf.tobytes()
                    await networkInterface.asend_video(jpg)

                    with frame_lock:
                        local_frame = img

            async def recv_video_and_decode() -> None:
                if not video_requested:
                    return
                nonlocal remote_frame
                while not stop_event.is_set():
                    try:
                        jpg = await asyncio.wait_for(networkInterface.arecv_video(), timeout=0.1)
                    except asyncio.TimeoutError:
                        continue
                    arr = np.frombuffer(jpg, dtype=np.uint8)
                    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                    if img is None:
                        continue
                    with frame_lock:
                        remote_frame = img

            async def ui_loop() -> None:
                # OpenCV UI must call waitKey periodically.
                cv2.namedWindow("Local", cv2.WINDOW_NORMAL)
                cv2.namedWindow("Remote", cv2.WINDOW_NORMAL)
                try:
                    while not stop_event.is_set():
                        lf = None
                        rf = None
                        with frame_lock:
                            if local_frame is not None:
                                lf = local_frame
                            if remote_frame is not None:
                                rf = remote_frame

                        if lf is not None:
                            cv2.imshow("Local", lf)
                        if rf is not None:
                            cv2.imshow("Remote", rf)

                        key = cv2.waitKey(1) & 0xFF
                        if key == ord('q'):
                            stop_event.set()
                            break
                        await asyncio.sleep(0.01)
                finally:
                    try:
                        cv2.destroyAllWindows()
                    except Exception:
                        pass

            tasks: list[asyncio.Task] = [
                asyncio.create_task(capture_and_send()),
                asyncio.create_task(recv_and_buffer()),
                asyncio.create_task(ui_loop()),
            ]
            if video_requested:
                tasks.append(asyncio.create_task(recv_video_and_decode()))
            if video_send_enabled:
                tasks.append(asyncio.create_task(capture_video_and_send()))

            done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            # If anything finishes (UI quit, error, disconnect), stop everything.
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
            await networkInterface.aclose()
            if upnp_mapping is not None:
                upnp_mapping.close()

    asyncio.run(run_app())

    # t_start = time.time()
    # fout = open("wave_out.wav", "wb")
    # wout = wave.open(fout, 'w')
    # wout.setframerate(mic.sampleRate())
    # wout.setnchannels(1)
    # wout.setsampwidth(2)
    # while time.time() < t_start + 5:
    #     data = mic.getData()
    #     wout.writeframes(np.asarray(data, dtype=np.int16))
    #     logger.info("Wrote packet")
    # wout.close()
    # fout.close()

if __name__ == "__main__":
    main()