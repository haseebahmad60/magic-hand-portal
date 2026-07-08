from __future__ import annotations

import math
from typing import Callable


class Ease:
    @staticmethod
    def linear(t: float) -> float:
        return t

    @staticmethod
    def ease_in_quad(t: float) -> float:
        return t * t

    @staticmethod
    def ease_out_quad(t: float) -> float:
        return t * (2.0 - t)

    @staticmethod
    def ease_in_out_quad(t: float) -> float:
        if t < 0.5:
            return 2.0 * t * t
        return 1.0 - (-2.0 * t + 2.0) ** 2 / 2.0


class Animator:
    """Stateful animator to smoothly transition values with configurable ease curves."""
    def __init__(
        self,
        initial_value: float = 0.0,
        speed_up: float = 2.5,
        speed_down: float = 1.8,
        easing: Callable[[float], float] = Ease.linear
    ):
        self.value = initial_value
        self.target = initial_value
        self.speed_up = speed_up
        self.speed_down = speed_down
        self.easing = easing

    def update(self, dt: float, active: bool) -> float:
        self.target = 1.0 if active else 0.0
        speed = self.speed_up if active else self.speed_down
        
        if self.value < self.target:
            self.value = min(self.target, self.value + speed * dt)
        elif self.value > self.target:
            self.value = max(self.target, self.value - speed * dt)
            
        return self.get_eased()

    def get_eased(self) -> float:
        return self.easing(self.value)
