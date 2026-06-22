"""Entry point for Audio Chat.

The application is now GUI-first. All of the device/network/audio/video logic
lives in :mod:`engine`, and the user interface lives in :mod:`gui`.
"""

from gui import run_gui


def main() -> None:
    raise SystemExit(run_gui())


if __name__ == "__main__":
    main()
