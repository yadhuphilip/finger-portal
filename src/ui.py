"""Overlay drawing helpers."""

from __future__ import annotations

import cv2
import numpy as np

from .portal import Portal

WHITE = (245, 245, 245)
BLACK = (15, 15, 15)
ACCENT = (0, 220, 180)
MUTED = (170, 170, 170)


def draw_text(
    img: np.ndarray,
    text: str,
    org: tuple[int, int],
    scale: float = 0.6,
    color: tuple[int, int, int] = WHITE,
    thickness: int = 1,
) -> None:
    (text_w, text_h), baseline = cv2.getTextSize(
        text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness
    )
    x, y = org
    cv2.rectangle(
        img,
        (x - 4, y - text_h - 4),
        (x + text_w + 4, y + baseline + 4),
        BLACK,
        -1,
    )
    cv2.putText(
        img,
        text,
        (x, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        thickness,
        cv2.LINE_AA,
    )


def draw_portal(
    img: np.ndarray,
    portal: Portal,
    filter_name: str,
    handedness: str,
) -> None:
    points = np.array(portal.points, dtype=np.int32).reshape((-1, 1, 2))
    cv2.polylines(img, [points], True, ACCENT, 2, cv2.LINE_AA)
    for px, py in portal.points:
        cv2.circle(img, (px, py), 5, ACCENT, -1, cv2.LINE_AA)

    x, y, _, _ = portal.bbox
    label_y = y - 10 if y > 28 else y + 22
    draw_text(img, f"{handedness} | {filter_name}", (x + 2, label_y), scale=0.5)


def draw_hud(
    img: np.ndarray,
    fps: float,
    filter_name: str,
    mirror: bool,
    hands: int,
) -> None:
    lines = [
        f"FPS {fps:5.1f}   hands {hands}   filter {filter_name}",
        f"mirror {'on' if mirror else 'off'}",
        "q quit | 1 grey 2 rainbow | t/clap toggle | f filter | m mirror | h overlay",
    ]
    for i, line in enumerate(lines):
        draw_text(
            img,
            line,
            (12, 26 + i * 24),
            scale=0.55,
            color=WHITE if i == 0 else MUTED,
        )
