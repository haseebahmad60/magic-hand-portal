from __future__ import annotations

import math
import time
import cv2
import random

from effects.base import BaseEffect
from effects.particles import ParticleSystem, Particle
from utils.math2d import Point, distance, polar
from effects.common import get_effect_center
from utils.animation import Animator, Ease


class SlashEffect(BaseEffect):
    name = "slash"

    def __init__(self, cfg=None):
        super().__init__(cfg)
        self.color = tuple(self.cfg.get("color", [255, 90, 190]))  # BGR: Magenta/Purple
        self.secondary = tuple(self.cfg.get("secondary_color", [255, 255, 255]))
        self.particles = ParticleSystem(gravity=6.0)
        self.trail: list[tuple[Point, float]] = []
        self.intensity = 0.0
        self.animator = Animator(initial_value=0.0, speed_up=2.5, speed_down=2.0, easing=Ease.linear)
        self.last_pos: Point | None = None

    def on_enter(self):
        self.last_pos = None

    def on_exit(self):
        self.last_pos = None

    def reset(self):
        self.trail.clear()
        self.particles.clear()
        self.animator.value = 0.0
        self.intensity = 0.0
        self.last_pos = None

    def _create_spark(self, c: Point, angle: float, speed: float) -> Particle:
        vx = math.cos(angle) * speed + random.uniform(-15, 15)
        vy = math.sin(angle) * speed + random.uniform(-15, 15)
        life = random.uniform(0.15, 0.55)
        return Particle(
            c.x,
            c.y,
            vx,
            vy,
            life,
            life,
            random.uniform(1.5, 3.5),
            self.color if random.random() < 0.6 else self.secondary,
            random.uniform(0.6, 1.2)  # z depth factor
        )

    def update(self, dt, hands, gesture):
        active = bool(hands) and gesture.stable_name == "slash"
        self.intensity = self.animator.update(dt, active)

        now = time.perf_counter()
        # Age out old trail points
        self.trail = [(p, t) for p, t in self.trail if now - t < 0.35]

        if hands and active:
            c = get_effect_center(hands)
            if self.last_pos is not None:
                dist = distance(c, self.last_pos)
                # Cap speed: a near-zero dt or a MediaPipe tracking teleport can make
                # this astronomical and drive thousands of particle allocations in one frame.
                speed = min(dist / max(1e-5, dt), 4000.0)
                if dist > 3.0:
                    self.trail.append((c, now))
                    # Spawn sparks perpendicular to direction if swiping quickly
                    if speed > 500.0:
                        angle = math.atan2(c.y - self.last_pos.y, c.x - self.last_pos.x)
                        perp = (angle + math.pi / 2, angle - math.pi / 2)
                        n_sparks = min(40, int(1 + speed * 0.006))  # hard cap
                        for _ in range(n_sparks):
                            spawn_angle = random.choice(perp) + random.uniform(-0.35, 0.35)
                            self.particles.items.append(
                                self._create_spark(c, spawn_angle, random.uniform(60, 200)))
            self.last_pos = c
        else:
            self.last_pos = None

        self.particles.update(dt, hands)

    def render(self, frame, layer, hands, gesture, t):
        # Render particles
        self.particles.render(layer)

        if len(self.trail) < 2 or self.intensity <= 0.01:
            return

        now = time.perf_counter()
        # Draw lines between consecutive points in the trail
        for i in range(1, len(self.trail)):
            p1, t1 = self.trail[i - 1]
            p2, t2 = self.trail[i]

            age = now - t2
            alpha = max(0.0, 1.0 - age / 0.35) * self.intensity
            if alpha <= 0.01:
                continue

            col = tuple(int(v * alpha) for v in self.color)
            sec_col = tuple(int(v * alpha) for v in self.secondary)
            thick = max(1, int(18 * alpha))
            inner_thick = max(1, int(6 * alpha))

            # Outer glow line
            cv2.line(layer, p1.as_int(), p2.as_int(), col, thick, cv2.LINE_AA)
            # Inner hot core
            cv2.line(layer, p1.as_int(), p2.as_int(), sec_col, inner_thick, cv2.LINE_AA)
