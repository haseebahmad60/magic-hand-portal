from __future__ import annotations

import random
import cv2
import numpy as np


class CameraManager:
    """Manages viewport offsets, scaling, and kinetic screen shake effects."""
    def __init__(self, enabled: bool = True):
        self.enabled = enabled
        self.offset_x = 0.0
        self.offset_y = 0.0
        self.shake_time = 0.0
        self.shake_duration = 0.0
        self.shake_amplitude = 0.0

    def shake(self, amplitude: float, duration: float):
        if not self.enabled:
            return
        self.shake_amplitude = max(self.shake_amplitude, amplitude)
        self.shake_duration = max(self.shake_duration, duration)
        self.shake_time = self.shake_duration

    def update(self, dt: float):
        if self.enabled and self.shake_time > 0.0:
            self.shake_time -= dt
            decay = self.shake_time / self.shake_duration
            # Apply random decaying offsets
            self.offset_x = random.uniform(-self.shake_amplitude, self.shake_amplitude) * decay
            self.offset_y = random.uniform(-self.shake_amplitude, self.shake_amplitude) * decay
        else:
            self.offset_x = 0.0
            self.offset_y = 0.0
            self.shake_amplitude = 0.0
            self.shake_time = 0.0

    def apply(self, frame: np.ndarray) -> np.ndarray:
        """Applies camera translation offsets via 2D affine warping."""
        if not self.enabled or (self.offset_x == 0.0 and self.offset_y == 0.0):
            return frame
        
        h, w = frame.shape[:2]
        M = np.float32([[1, 0, self.offset_x], [0, 1, self.offset_y]])
        return cv2.warpAffine(frame, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
