"""Custom filter registry and portal compositing."""

from __future__ import annotations

from collections import OrderedDict
from typing import Callable

import cv2
import numpy as np

from .portal import Portal

FilterFn = Callable[[np.ndarray], np.ndarray]


def none(img: np.ndarray) -> np.ndarray:
    return img.copy()


def grayscale(img: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def sepia(img: np.ndarray) -> np.ndarray:
    matrix = np.array(
        [
            [0.272, 0.534, 0.131],
            [0.349, 0.686, 0.168],
            [0.393, 0.769, 0.189],
        ],
        dtype=np.float32,
    )
    out = cv2.transform(img, matrix)
    return np.clip(out, 0, 255).astype(np.uint8)


def invert(img: np.ndarray) -> np.ndarray:
    return cv2.bitwise_not(img)


def cool(img: np.ndarray) -> np.ndarray:
    out = img.astype(np.float32)
    out[..., 0] *= 1.20  # Blue
    out[..., 1] *= 1.05  # Green
    out[..., 2] *= 0.80  # Red
    return np.clip(out, 0, 255).astype(np.uint8)


def warm(img: np.ndarray) -> np.ndarray:
    out = img.astype(np.float32)
    out[..., 0] *= 0.80
    out[..., 1] *= 1.02
    out[..., 2] *= 1.20
    return np.clip(out, 0, 255).astype(np.uint8)


def edges(img: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    detected = cv2.Canny(gray, 60, 140)
    out = np.zeros_like(img)
    out[..., 1] = detected  # green edges on black
    return out


def cartoon(img: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.medianBlur(gray, 5)
    outline = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_MEAN_C,
        cv2.THRESH_BINARY,
        9,
        9,
    )
    color = cv2.bilateralFilter(img, 9, 250, 250)
    return cv2.bitwise_and(color, color, mask=outline)


def vivid(img: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 1] = np.clip(hsv[..., 1] * 1.65, 0, 255)  # saturation
    hsv[..., 2] = np.clip(hsv[..., 2] * 1.05, 0, 255)  # brightness
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


def rainbow(img: np.ndarray) -> np.ndarray:
    """Map brightness to a full-spectrum rainbow (colour mode)."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    hsv = np.empty_like(img)
    hsv[..., 0] = (gray.astype(np.uint16) * 179 // 255).astype(np.uint8)
    hsv[..., 1] = 255
    hsv[..., 2] = np.clip(gray.astype(np.float32) * 0.8 + 60, 0, 255).astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


FILTERS: "OrderedDict[str, FilterFn]" = OrderedDict(
    [
        ("none", none),
        ("grayscale", grayscale),
        ("sepia", sepia),
        ("invert", invert),
        ("cool", cool),
        ("warm", warm),
        ("vivid", vivid),
        ("rainbow", rainbow),
        ("cartoon", cartoon),
        ("edges", edges),
    ]
)
FILTER_ORDER: list[str] = list(FILTERS)

# Numeric shortcuts: 1 = grey, 2 = colour (rainbow).
FILTER_ALIASES: dict[str, str] = {"1": "grayscale", "2": "rainbow"}


def next_filter(name: str) -> str:
    index = FILTER_ORDER.index(name) if name in FILTER_ORDER else 0
    return FILTER_ORDER[(index + 1) % len(FILTER_ORDER)]


def rounded_rect_mask(shape: tuple[int, int], radius: int) -> np.ndarray:
    """Single-channel 0/255 mask with rounded corners."""
    height, width = shape
    radius = max(0, min(int(radius), width // 2, height // 2))
    mask = np.zeros((height, width), dtype=np.uint8)
    if radius == 0:
        mask[:] = 255
        return mask

    cv2.rectangle(mask, (radius, 0), (width - radius - 1, height - 1), 255, -1)
    cv2.rectangle(mask, (0, radius), (width - 1, height - radius - 1), 255, -1)
    for cx, cy in (
        (radius, radius),
        (width - radius - 1, radius),
        (radius, height - radius - 1),
        (width - radius - 1, height - radius - 1),
    ):
        cv2.circle(mask, (cx, cy), radius, 255, -1)
    return mask


def portal_mask(portal: Portal, corner_radius: int = 18) -> np.ndarray:
    """Mask of the portal polygon, in bounding-box coordinates."""
    x, y, w, h = portal.bbox
    if corner_radius > 0 and portal.is_axis_aligned_rectangle:
        return rounded_rect_mask((h, w), corner_radius)

    mask = np.zeros((h, w), dtype=np.uint8)
    points = np.array([[px - x, py - y] for px, py in portal.points], dtype=np.int32)
    cv2.fillPoly(mask, [points], 255)
    # Slight blur for anti-aliased polygon edges.
    return cv2.GaussianBlur(mask, (5, 5), 0)


def apply_to_portal(
    frame: np.ndarray,
    portal: Portal,
    filter_name: str,
    corner_radius: int = 18,
) -> np.ndarray:
    """Apply a filter inside the portal polygon only, leaving the rest untouched."""
    x, y, w, h = portal.bbox
    if w <= 0 or h <= 0:
        return frame
    roi = frame[y : y + h, x : x + w]
    if roi.size == 0:
        return frame

    filter_fn = FILTERS.get(filter_name, FILTERS["none"])
    filtered = filter_fn(roi)
    if filtered.shape != roi.shape:
        filtered = cv2.resize(filtered, (w, h))

    mask = portal_mask(portal, corner_radius).astype(np.float32) / 255.0
    mask = mask[..., None]
    blended = filtered.astype(np.float32) * mask + roi.astype(np.float32) * (1.0 - mask)
    frame[y : y + h, x : x + w] = blended.astype(np.uint8)
    return frame
