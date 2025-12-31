"""Bandwidth test for the audio-chat TCP framing protocol.

This repo's network transport is a simple TCP stream with length-prefixed frames:

    [4-byte big-endian length][payload bytes]

This script measures sustained throughput by sending fixed-size frames for a
specified duration.

Usage examples:
  # One terminal (server)
  python test_bandwidth.py --mode server --bind 0.0.0.0 --port 8888

  # Another terminal (client)
  python test_bandwidth.py --mode client --host 127.0.0.1 --port 8888 --duration 10 --frame-bytes 65536

  # Single-process loopback
  python test_bandwidth.py --mode loopback --host 127.0.0.1 --port 8888 --duration 10
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import socket
import time
from dataclasses import dataclass


@dataclass
class Stats:
    start: float
    last_report: float
    payload_bytes: int = 0
    frames: int = 0

    def add(self, payload_len: int) -> None:
        self.payload_bytes += int(payload_len)
        self.frames += 1


def _format_rate(bytes_per_sec: float) -> str:
    mib_s = bytes_per_sec / (1024 * 1024)
    mbit_s = (bytes_per_sec * 8) / 1_000_000
    return f"{mib_s:,.2f} MiB/s ({mbit_s:,.2f} Mbit/s)"


class FramedStream:
    """Length-prefixed framing over asyncio streams."""

    def __init__(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
        self._reader = reader
        self._writer = writer
        self._rx_buf = bytearray()

    @property
    def is_closing(self) -> bool:
        return self._writer.is_closing()

    def set_nodelay(self, enabled: bool) -> None:
        try:
            sock = self._writer.get_extra_info("socket")
            if sock is not None:
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1 if enabled else 0)
        except Exception:
            pass

    def write_frame(self, payload: bytes) -> None:
        header = len(payload).to_bytes(4, byteorder="big", signed=False)
        self._writer.write(header)
        self._writer.write(payload)

    async def drain(self) -> None:
        await self._writer.drain()

    async def read_frame(self) -> bytes:
        while True:
            # Try to parse from existing buffer first.
            if len(self._rx_buf) >= 4:
                n = int.from_bytes(self._rx_buf[0:4], byteorder="big", signed=False)
                if n <= 0:
                    del self._rx_buf[:4]
                    continue
                if len(self._rx_buf) >= 4 + n:
                    payload = bytes(self._rx_buf[4 : 4 + n])
                    del self._rx_buf[: 4 + n]
                    return payload

            chunk = await self._reader.read(64 * 1024)
            if chunk == b"":
                raise EOFError("peer closed")
            self._rx_buf.extend(chunk)

    async def aclose(self) -> None:
        try:
            self._writer.close()
            await self._writer.wait_closed()
        except Exception:
            pass


async def _report_loop(
    label: str,
    stats: Stats,
    report_interval_s: float,
    stop_evt: asyncio.Event,
) -> None:
    while not stop_evt.is_set():
        await asyncio.sleep(report_interval_s)
        now = time.perf_counter()
        elapsed = max(1e-9, now - stats.start)
        total_rate = stats.payload_bytes / elapsed

        print(
            f"[{label}] {elapsed:,.2f}s  frames={stats.frames:,}  "
            f"bytes={stats.payload_bytes:,}  rate={_format_rate(total_rate)}"
        )
        stats.last_report = now


async def run_server(
    bind: str,
    port: int,
    echo: bool,
    report_interval_s: float,
    server_duration_s: float | None,
    connect_timeout_s: float,
    shutdown_grace_s: float,
) -> None:
    client_connected = asyncio.Event()
    stop_evt = asyncio.Event()
    current_writer: asyncio.StreamWriter | None = None

    async def handle_client(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        nonlocal stop_evt, current_writer
        fs = FramedStream(reader, writer)
        fs.set_nodelay(True)
        current_writer = writer

        peer = writer.get_extra_info("peername")
        print(f"Client connected: {peer}")
        stats = Stats(start=time.perf_counter(), last_report=time.perf_counter())
        client_connected.set()

        reporter = asyncio.create_task(_report_loop("server", stats, report_interval_s, stop_evt))
        try:
            while not stop_evt.is_set():
                try:
                    payload = await asyncio.wait_for(fs.read_frame(), timeout=0.5)
                except asyncio.TimeoutError:
                    continue
                stats.add(len(payload))
                if echo:
                    fs.write_frame(payload)
                    # Drain occasionally; for echo we want to avoid unbounded buffering.
                    if stats.frames % 128 == 0:
                        await fs.drain()
        except (EOFError, asyncio.IncompleteReadError, ConnectionResetError):
            pass
        finally:
            stop_evt.set()
            reporter.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await reporter
            await fs.aclose()
            current_writer = None
            print("Client disconnected")

    server = await asyncio.start_server(handle_client, bind, port)
    sockets = server.sockets or []
    if sockets:
        addr = sockets[0].getsockname()
        print(f"Listening on {addr[0]}:{addr[1]}  echo={'on' if echo else 'off'}")
    else:
        print(f"Listening on {bind}:{port}  echo={'on' if echo else 'off'}")

    async with server:
        if server_duration_s is None:
            await server.serve_forever()
            return

        if connect_timeout_s <= 0:
            raise ValueError("connect_timeout_s must be > 0")

        start = time.perf_counter()
        try:
            await asyncio.wait_for(client_connected.wait(), timeout=connect_timeout_s)
        except asyncio.TimeoutError:
            elapsed = time.perf_counter() - start
            print(f"No client connected within {connect_timeout_s:.2f}s (elapsed {elapsed:.2f}s); stopping server")
            stop_evt.set()
            return

        # Run for the requested duration after a client connects.
        await asyncio.sleep(max(0.0, server_duration_s))
        stop_evt.set()
        # Allow the client a moment to shut down cleanly before we force-close.
        await asyncio.sleep(max(0.0, shutdown_grace_s))
        if current_writer is not None and not current_writer.is_closing():
            try:
                current_writer.close()
                await current_writer.wait_closed()
            except Exception:
                pass


async def run_client(
    host: str,
    port: int,
    duration_s: float,
    frame_bytes: int,
    expect_echo: bool,
    report_interval_s: float,
    drain_every_bytes: int,
) -> None:
    reader, writer = await asyncio.open_connection(host, port)
    fs = FramedStream(reader, writer)
    fs.set_nodelay(True)

    tx_stats = Stats(start=time.perf_counter(), last_report=time.perf_counter())
    rx_stats = Stats(start=tx_stats.start, last_report=tx_stats.start)

    stop_evt = asyncio.Event()

    async def sender() -> None:
        payload = b"x" * frame_bytes
        deadline = time.perf_counter() + duration_s
        buffered = 0
        try:
            while time.perf_counter() < deadline:
                fs.write_frame(payload)
                tx_stats.add(len(payload))
                buffered += 4 + len(payload)
                if buffered >= drain_every_bytes:
                    await fs.drain()
                    buffered = 0
            await fs.drain()
        except (ConnectionResetError, BrokenPipeError, OSError):
            # Peer may close when server-duration expires; treat as normal shutdown.
            pass
        stop_evt.set()

    async def receiver() -> None:
        if not expect_echo:
            await stop_evt.wait()
            return
        try:
            while not stop_evt.is_set():
                payload = await asyncio.wait_for(fs.read_frame(), timeout=0.5)
                rx_stats.add(len(payload))
        except (asyncio.TimeoutError, EOFError, ConnectionResetError, asyncio.IncompleteReadError):
            pass

    reporter = asyncio.create_task(_report_loop("client-tx", tx_stats, report_interval_s, stop_evt))
    rx_reporter = None
    if expect_echo:
        rx_reporter = asyncio.create_task(_report_loop("client-rx", rx_stats, report_interval_s, stop_evt))

    try:
        await asyncio.gather(sender(), receiver())
    finally:
        stop_evt.set()
        reporter.cancel()
        if rx_reporter is not None:
            rx_reporter.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await reporter
        if rx_reporter is not None:
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await rx_reporter

        elapsed = max(1e-9, time.perf_counter() - tx_stats.start)
        print("\nFinal:")
        print(f"  TX: frames={tx_stats.frames:,} bytes={tx_stats.payload_bytes:,} rate={_format_rate(tx_stats.payload_bytes / elapsed)}")
        if expect_echo:
            print(f"  RX: frames={rx_stats.frames:,} bytes={rx_stats.payload_bytes:,} rate={_format_rate(rx_stats.payload_bytes / elapsed)}")

        try:
            await fs.aclose()
        except Exception:
            pass


async def run_loopback(
    host: str,
    port: int,
    duration_s: float,
    frame_bytes: int,
    echo: bool,
    report_interval_s: float,
    drain_every_bytes: int,
    connect_timeout_s: float,
    shutdown_grace_s: float,
) -> None:
    # Run a server bound to host, then run the client against it.
    server_task = asyncio.create_task(
        run_server(
            bind=host,
            port=port,
            echo=echo,
            report_interval_s=report_interval_s,
            server_duration_s=duration_s,
            connect_timeout_s=connect_timeout_s,
            shutdown_grace_s=shutdown_grace_s,
        )
    )
    try:
        # Give the server a moment to bind.
        await asyncio.sleep(0.1)
        await run_client(
            host=host,
            port=port,
            duration_s=duration_s,
            frame_bytes=frame_bytes,
            expect_echo=echo,
            report_interval_s=report_interval_s,
            drain_every_bytes=drain_every_bytes,
        )
    finally:
        server_task.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await server_task


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Measure max throughput of the TCP framed transport.")
    p.add_argument("--mode", choices=["server", "client", "loopback"], required=True)
    p.add_argument("--host", default="127.0.0.1", help="Target host (client/loopback).")
    p.add_argument("--bind", default="0.0.0.0", help="Bind address (server).")
    p.add_argument("--port", type=int, default=8888)
    p.add_argument("--duration", type=float, default=10.0, help="Client duration in seconds.")
    p.add_argument(
        "--server-duration",
        type=float,
        default=0.0,
        help="(Server) Stop after this many seconds once a client connects (0 = run forever).",
    )
    p.add_argument(
        "--connect-timeout",
        type=float,
        default=10.0,
        help="(Server/loopback) Seconds to wait for a client connection before stopping.",
    )
    p.add_argument(
        "--shutdown-grace",
        type=float,
        default=0.5,
        help="(Server/loopback) Extra seconds to allow a clean disconnect before force-closing.",
    )
    p.add_argument("--frame-bytes", type=int, default=64 * 1024, help="Payload bytes per frame.")
    p.add_argument("--echo", action="store_true", help="Server echoes frames back; client will measure RX too.")
    p.add_argument("--report-interval", type=float, default=1.0)
    p.add_argument(
        "--drain-every-bytes",
        type=int,
        default=4 * 1024 * 1024,
        help="Call drain() after buffering this many bytes (client).",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()

    try:
        if args.mode == "server":
            server_duration_s = None if args.server_duration <= 0 else float(args.server_duration)
            asyncio.run(
                run_server(
                    bind=args.bind,
                    port=args.port,
                    echo=args.echo,
                    report_interval_s=args.report_interval,
                    server_duration_s=server_duration_s,
                    connect_timeout_s=float(args.connect_timeout),
                    shutdown_grace_s=float(args.shutdown_grace),
                )
            )
        elif args.mode == "client":
            asyncio.run(
                run_client(
                    host=args.host,
                    port=args.port,
                    duration_s=args.duration,
                    frame_bytes=args.frame_bytes,
                    expect_echo=args.echo,
                    report_interval_s=args.report_interval,
                    drain_every_bytes=args.drain_every_bytes,
                )
            )
        else:
            asyncio.run(
                run_loopback(
                    host=args.host,
                    port=args.port,
                    duration_s=args.duration,
                    frame_bytes=args.frame_bytes,
                    echo=args.echo,
                    report_interval_s=args.report_interval,
                    drain_every_bytes=args.drain_every_bytes,
                    connect_timeout_s=float(args.connect_timeout),
                    shutdown_grace_s=float(args.shutdown_grace),
                )
            )
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
