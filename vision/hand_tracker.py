from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import mediapipe as mp

from utils.math2d import Point, midpoint, distance


@dataclass(slots=True)
class HandData:
    label: str
    score: float
    landmarks: list[Point]
    z_values: list[float]

    @property
    def wrist(self) -> Point: return self.landmarks[0]
    @property
    def thumb_tip(self) -> Point: return self.landmarks[4]
    @property
    def index_tip(self) -> Point: return self.landmarks[8]
    @property
    def middle_tip(self) -> Point: return self.landmarks[12]
    @property
    def ring_tip(self) -> Point: return self.landmarks[16]
    @property
    def pinky_tip(self) -> Point: return self.landmarks[20]

    @property
    def palm_center(self) -> Point:
        return midpoint([self.landmarks[i] for i in (0, 5, 9, 13, 17)])

    @property
    def palm_size(self) -> float:
        return max(20.0, distance(self.landmarks[0], self.landmarks[9]))


class HandTracker:
    def __init__(self, max_num_hands=2, model_complexity=1, min_detection_confidence=0.65, min_tracking_confidence=0.65):
        self.mp_hands = mp.solutions.hands
        self.mp_draw = mp.solutions.drawing_utils
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=max_num_hands,
            model_complexity=model_complexity,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )

    def process(self, frame_bgr) -> list[HandData]:
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        result = self.hands.process(rgb)
        hands: list[HandData] = []
        if not result.multi_hand_landmarks:
            return hands
        handedness = result.multi_handedness or []
        for idx, hand_lms in enumerate(result.multi_hand_landmarks):
            label = "Unknown"
            score = 0.0
            if idx < len(handedness):
                cls = handedness[idx].classification[0]
                label, score = cls.label, cls.score
            pts = [Point(lm.x * w, lm.y * h) for lm in hand_lms.landmark]
            zs = [lm.z for lm in hand_lms.landmark]
            hands.append(HandData(label=label, score=score, landmarks=pts, z_values=zs))
        return hands

    def close(self):
        self.hands.close()
