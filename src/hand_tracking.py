"""Hand and fingertip detection built on MediaPipe's hand landmarks."""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import mediapipe as mp
import numpy as np

# MediaPipe landmark ids.
WRIST = 0
THUMB_TIP = 4
INDEX_TIP = 8
MIDDLE_MCP = 9


@dataclass(frozen=True)
class HandTips:
    """Fingertips plus palm centre/scale for one hand."""

    thumb: tuple[int, int]
    index: tuple[int, int]
    palm: tuple[int, int]
    span: float
    handedness: str
    confidence: float


def _to_pixel(landmark: object, width: int, height: int) -> tuple[int, int]:
    x = int(round(getattr(landmark, "x") * width))
    y = int(round(getattr(landmark, "y") * height))
    x = max(0, min(x, width - 1))
    y = max(0, min(y, height - 1))
    return x, y


def _palm_center(landmarks: object, width: int, height: int) -> tuple[int, int]:
    wrist = _to_pixel(landmarks.landmark[WRIST], width, height)
    middle = _to_pixel(landmarks.landmark[MIDDLE_MCP], width, height)
    return (wrist[0] + middle[0]) // 2, (wrist[1] + middle[1]) // 2


def _hand_span(landmarks: object, width: int, height: int) -> float:
    wrist = _to_pixel(landmarks.landmark[WRIST], width, height)
    middle = _to_pixel(landmarks.landmark[MIDDLE_MCP], width, height)
    return max(1.0, math.hypot(wrist[0] - middle[0], wrist[1] - middle[1]))


class HandTracker:
    """Wraps MediaPipe Hands and exposes only thumb/index fingertips."""

    def __init__(
        self,
        max_hands: int = 2,
        detection_confidence: float = 0.6,
        tracking_confidence: float = 0.5,
        model_complexity: int = 1,
    ) -> None:
        self._hands = mp.solutions.hands.Hands(
            static_image_mode=False,
            max_num_hands=max_hands,
            model_complexity=model_complexity,
            min_detection_confidence=detection_confidence,
            min_tracking_confidence=tracking_confidence,
        )

    def process(self, frame_bgr: np.ndarray) -> list[HandTips]:
        height, width = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        results = self._hands.process(rgb)

        tips: list[HandTips] = []
        if not results.multi_hand_landmarks:
            return tips

        handedness = results.multi_handedness or []
        for i, landmarks in enumerate(results.multi_hand_landmarks):
            label = "Hand"
            score = 0.0
            if i < len(handedness) and handedness[i].classification:
                classification = handedness[i].classification[0]
                label = classification.label
                score = float(classification.score)

            tips.append(
                HandTips(
                    thumb=_to_pixel(landmarks.landmark[THUMB_TIP], width, height),
                    index=_to_pixel(landmarks.landmark[INDEX_TIP], width, height),
                    palm=_palm_center(landmarks, width, height),
                    span=_hand_span(landmarks, width, height),
                    handedness=label,
                    confidence=score,
                )
            )
        return tips

    def close(self) -> None:
        self._hands.close()

    def __enter__(self) -> "HandTracker":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()
