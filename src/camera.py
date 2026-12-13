"""Cross-platform webcam capture (macOS and Windows 11)."""

from __future__ import annotations

import platform
import time

import cv2
import numpy as np


def backend_candidates() -> list[int]:
    """Return capture backends to try, most reliable first, per platform."""
    system = platform.system()
    if system == "Darwin":
        return [cv2.CAP_AVFOUNDATION, cv2.CAP_ANY]
    if system == "Windows":
        # DirectShow is usually the most reliable for built-in laptop cameras,
        # Media Foundation is a good fallback.
        return [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]
    return [cv2.CAP_V4L2, cv2.CAP_ANY]


class Camera:
    """Thin wrapper around cv2.VideoCapture with platform-aware fallbacks."""

    def __init__(
        self,
        index: int = 0,
        width: int = 1280,
        height: int = 720,
    ) -> None:
        self.index = index
        self.width = width
        self.height = height
        self._cap: cv2.VideoCapture | None = None

    def open(self) -> "Camera":
        errors: list[str] = []
        for backend in backend_candidates():
            cap = cv2.VideoCapture(self.index, backend)
            if not cap.isOpened():
                cap.release()
                errors.append(f"backend {backend}: could not open")
                continue

            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)

            # Some cameras need a few warm-up reads before the first frame.
            for _ in range(10):
                ok, frame = cap.read()
                if ok and frame is not None:
                    self._cap = cap
                    return self
                time.sleep(0.05)

            cap.release()
            errors.append(f"backend {backend}: opened but returned no frames")

        details = "; ".join(errors) if errors else "no backends available"
        raise RuntimeError(
            f"Could not open camera index {self.index} ({details}).\n"
            "Check that no other app is using the camera, that camera "
            "permission is granted, and try another index with --camera."
        )

    def read(self) -> np.ndarray | None:
        if self._cap is None:
            raise RuntimeError("Camera is not open. Call open() first.")
        # A few transient failures happen on both macOS and Windows; retry
        # briefly before treating the camera as stopped.
        for _ in range(5):
            ok, frame = self._cap.read()
            if ok and frame is not None:
                return frame
            time.sleep(0.02)
        return None

    def release(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __enter__(self) -> "Camera":
        return self.open()

    def __exit__(self, *exc_info: object) -> None:
        self.release()


def probe_cameras(max_index: int = 4, warmup: int = 3) -> list[int]:
    """Return indexes that can actually deliver a frame, without a window."""
    found: list[int] = []
    for index in range(max_index):
        for backend in backend_candidates():
            cap = cv2.VideoCapture(index, backend)
            if not cap.isOpened():
                cap.release()
                continue
            ok = False
            for _ in range(warmup):
                ok, frame = cap.read()
                if ok and frame is not None:
                    break
            cap.release()
            if ok:
                found.append(index)
                break
    return found
