from __future__ import annotations

import math
from dataclasses import dataclass
from collections import deque

from vision.hand_tracker import HandData
from utils.math2d import distance


@dataclass(slots=True)
class GestureResult:
    name: str = "none"
    confidence: float = 0.0
    is_stable: bool = False
    stable_name: str = "none"
    fingers: dict[str, bool] | None = None


class GestureEngine:
    def __init__(self, stability_frames: int = 4):
        self.stability_frames = stability_frames
        self.history = deque(maxlen=12)  # Expanded history window
        self.last_stable = "none"
        self.stable_count = 0

    def classify(self, hands: list[HandData]) -> GestureResult:
        if not hands:
            self.history.append("none")
            stable = self._stable()
            return GestureResult("none", 0.0, stable == "none", stable, {})
        if len(hands) >= 2:
            g = self._classify_two_hands(hands[0], hands[1])
        else:
            g = self._classify_one(hands[0])
        self.history.append(g.name)
        stable = self._stable()
        return GestureResult(
            name=g.name,
            confidence=g.confidence,
            is_stable=(g.name == stable),
            stable_name=stable,
            fingers=g.fingers
        )

    def _stable(self) -> str:
        if not self.history:
            return "none"
        counts: dict[str, int] = {}
        for item in self.history:
            counts[item] = counts.get(item, 0) + 1
        most_frequent = max(counts, key=counts.get)
        freq = counts[most_frequent]
        # Only transition when a challenger reaches the threshold AND is different,
        # preventing two evenly-matched gestures from ping-ponging.
        if most_frequent != self.last_stable and freq >= self.stability_frames:
            self.last_stable = most_frequent
        self.stable_count = freq
        return self.last_stable

    def _finger_states(self, h: HandData) -> dict[str, bool]:
        lm = h.landmarks
        wrist = lm[0]
        
        # Scale and rotation-independent straightness check
        def straight(mcp_idx, pip_idx, tip_idx):
            mcp, pip, tip = lm[mcp_idx], lm[pip_idx], lm[tip_idx]
            dx1, dy1 = pip.x - mcp.x, pip.y - mcp.y
            dx2, dy2 = tip.x - pip.x, tip.y - pip.y
            len1 = math.hypot(dx1, dy1)
            len2 = math.hypot(dx2, dy2)
            if len1 < 1e-4 or len2 < 1e-4:
                return False
            # Dot product of normalized vectors
            cos_angle = (dx1 * dx2 + dy1 * dy2) / (len1 * len2)
            return cos_angle > 0.65

        # Thumb: CMC(1), MCP(2), IP(3), Tip(4). Knuckle is MCP(2).
        # Check distance from wrist & index knuckle to ensure it's extended outwards.
        thumb_extended = distance(wrist, lm[4]) > distance(wrist, lm[3]) * 1.06 and distance(lm[4], lm[5]) > h.palm_size * 0.45

        return {
            "thumb": thumb_extended,
            "index": straight(5, 6, 8) or distance(wrist, lm[8]) > distance(wrist, lm[6]) * 1.15,
            "middle": straight(9, 10, 12) or distance(wrist, lm[12]) > distance(wrist, lm[10]) * 1.15,
            "ring": straight(13, 14, 16) or distance(wrist, lm[16]) > distance(wrist, lm[14]) * 1.12,
            "pinky": straight(17, 18, 20) or distance(wrist, lm[20]) > distance(wrist, lm[18]) * 1.09,
        }

    def _classify_one(self, h: HandData) -> GestureResult:
        f = self._finger_states(h)
        extended = sum(f.values())
        non_thumb = sum(v for k, v in f.items() if k != "thumb")
        pinch_dist = distance(h.thumb_tip, h.index_tip) / h.palm_size
        # Real pinch: thumb-index close AND the other 3 fingers are curled.
        # Without this guard a closed fist (thumb over index) also fires pinch.
        if pinch_dist < 0.42 and non_thumb <= 1:
            return GestureResult("pinch", 0.95, fingers=f)
        if f["index"] and f["middle"] and f["ring"] and f["pinky"] and not f["thumb"]:
            return GestureResult("slash", 0.92, fingers=f)
        if extended >= 4:
            return GestureResult("open_palm", min(1.0, extended / 5), fingers=f)
        if f["index"] and not f["middle"] and not f["ring"] and not f["pinky"]:
            return GestureResult("point", 0.92, fingers=f)
        if non_thumb == 0:  # true fist: no non-thumb finger extended
            return GestureResult("fist", 0.9, fingers=f)
        if f["index"] and f["middle"] and not f["ring"] and not f["pinky"]:
            return GestureResult("two_fingers", 0.88, fingers=f)
        return GestureResult("unknown", 0.35, fingers=f)

    def _classify_two_hands(self, a: HandData, b: HandData) -> GestureResult:
        fa = self._finger_states(a)
        fb = self._finger_states(b)
        if sum(fa.values()) >= 4 and sum(fb.values()) >= 4:
            return GestureResult("two_open_hands", 0.98, fingers={"left_open": True, "right_open": True})
        if distance(a.index_tip, b.index_tip) < (a.palm_size + b.palm_size) * 0.5:
            return GestureResult("two_hand_focus", 0.9, fingers={})
        return self._classify_one(a)

