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

try:
    import miniupnpc  # type: ignore
except Exception:  # pragma: no cover
    miniupnpc = None


class _UpnpPortMapping:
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

class webWrapper:

    def __init__(self, ip, port, isHost, bind_ip: str = "0.0.0.0", bind_port: int | None = None):

        self.__ip = ip
        self.__port = port
        self.__is_host = isHost
        self.__bind_ip = bind_ip
        self.__bind_port = int(bind_port) if bind_port is not None else int(port)
        
        # Stream transport is byte-oriented; we frame messages so RX can reconstruct
        # fixed-size PCM blocks without depending on TCP chunk boundaries.
        # Keep these small to avoid multi-second latency. With 512-sample frames at 16 kHz,
        # each frame is ~32 ms. 16 frames ~= 512 ms of buffering.
        self.__rx_frames: asyncio.Queue[bytes] = asyncio.Queue(maxsize=16)
        self.__tx_frames: asyncio.Queue[bytes] = asyncio.Queue(maxsize=16)
        self.__rx_buf = bytearray()

        self.__connected = asyncio.Event()

        self.__reader: asyncio.StreamReader|None = None
        self.__writer: asyncio.StreamWriter|None = None

        self.__server = None

        self.__connectionLoopTask: asyncio.Task|None = None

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
                # TX: drain a few frames per tick to keep up.
                for _ in range(8):
                    try:
                        payload = self.__tx_frames.get_nowait()
                    except asyncio.QueueEmpty:
                        break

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
                        try:
                            self.__rx_frames.put_nowait(payload)
                        except asyncio.QueueFull:
                            # Jitter buffer full; drop oldest audio.
                            try:
                                _ = self.__rx_frames.get_nowait()
                            except asyncio.QueueEmpty:
                                pass
                            try:
                                self.__rx_frames.put_nowait(payload)
                            except asyncio.QueueFull:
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

    async def asend(self, payload: bytes) -> None:
        if not isinstance(payload, (bytes, bytearray, memoryview)):
            raise TypeError("payload must be bytes-like")
        await self.wait_connected()
        # Real-time policy: if we're falling behind, drop older audio.
        data = bytes(payload)
        try:
            self.__tx_frames.put_nowait(data)
        except asyncio.QueueFull:
            try:
                _ = self.__tx_frames.get_nowait()
            except asyncio.QueueEmpty:
                pass
            try:
                self.__tx_frames.put_nowait(data)
            except asyncio.QueueFull:
                pass

    async def arecv(self) -> bytes:
        await self.wait_connected()
        return await self.__rx_frames.get()
    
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
def main(device_index, dest_ip, dest_port, bind_ip, bind_port, upnp, host, mute):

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
            upnp_mapping = _UpnpPortMapping(external_port=external_port, internal_port=internal_port)
            try:
                upnp_mapping.open()
            except Exception as e:
                logger.warning(f"UPnP setup failed (continuing without it): {e}")
                upnp_mapping = None

        networkInterface = webWrapper(dest_ip, dest_port, host, bind_ip=bind_ip, bind_port=effective_bind_port)
        await networkInterface.aconnect()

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
            async def capture_and_send() -> None:
                while True:
                    # PvRecorder.read() is blocking; don't stall the asyncio loop.
                    frame = await asyncio.to_thread(mic.getData)
                    pcm = np.asarray(frame, dtype=np.int16).tobytes()
                    # Send fixed-size blocks to keep playback stable.
                    if len(pcm) != bytes_per_frame:
                        pcm = pcm[:bytes_per_frame].ljust(bytes_per_frame, b"\x00")
                    await networkInterface.asend(pcm)

            async def recv_and_buffer() -> None:
                while True:
                    pcm = await networkInterface.arecv()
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

            await asyncio.gather(capture_and_send(), recv_and_buffer())
        finally:
            if stream is not None:
                try:
                    stream.stop()
                    stream.close()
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