from __future__ import annotations

import math
import random
from dataclasses import dataclass
from collections import deque

import cv2

from utils.math2d import Point, polar


@dataclass(slots=True)
class Particle:
    x: float
    y: float
    vx: float
    vy: float
    life: float
    max_life: float
    radius: float
    color: tuple[int, int, int]
    z: float  # Depth factor: smaller z means farther/smaller, larger z means closer/larger.


class ParticleSystem:
    # max_particles reduced from 900 -> 400: cuts worst-case render loop by 56%
    def __init__(self, max_particles=400, gravity=8.0):
        self.max_particles = max_particles
        self.gravity = gravity
        self.items: deque[Particle] = deque(maxlen=max_particles)

    def clear(self):
        self.items.clear()

    def spawn_ring(self, center: Point, radius: float, color, count: int, speed=90.0, hand_vel=(0.0, 0.0)):
        hvx, hvy = hand_vel
        for _ in range(count):
            a = random.random() * math.tau
            p = polar(center, radius + random.uniform(-8, 8), a)
            outward = random.uniform(0.35, 0.95)

            # Add swirling tangent components
            tx, ty = -math.sin(a), math.cos(a)
            rot_speed = speed * random.uniform(0.6, 1.2)

            # Inherit 40% of the hand's motion vector
            vx = math.cos(a) * speed * outward + tx * rot_speed + hvx * 0.4 + random.uniform(-15, 15)
            vy = math.sin(a) * speed * outward + ty * rot_speed + hvy * 0.4 + random.uniform(-15, 15)

            life = random.uniform(0.35, 0.95)
            z = random.uniform(0.4, 1.2)  # depth scale
            self.items.append(Particle(p.x, p.y, vx, vy, life, life, random.uniform(2.0, 5.0), tuple(color), z))

    def spawn_burst(self, center: Point, color, count: int, speed=160.0, hand_vel=(0.0, 0.0)):
        hvx, hvy = hand_vel
        for _ in range(count):
            a = random.random() * math.tau
            s = random.uniform(speed * 0.2, speed)
            life = random.uniform(0.18, 0.75)
            z = random.uniform(0.5, 1.1)
            vx = math.cos(a) * s + hvx * 0.4
            vy = math.sin(a) * s + hvy * 0.4
            self.items.append(Particle(center.x, center.y, vx, vy, life, life, random.uniform(2.0, 6.0), tuple(color), z))

    def spawn_snow(self, center: Point, radius: float, color, count: int):
        for _ in range(count):
            a = random.random() * math.tau
            r = random.uniform(0, radius)
            p = polar(center, r, a)
            vx = math.cos(a) * random.uniform(5, 25) + random.uniform(-10, 10)
            vy = random.uniform(15, 45)
            life = random.uniform(0.4, 1.3)
            z = random.uniform(0.6, 1.2)
            self.items.append(Particle(p.x, p.y, vx, vy, life, life, random.uniform(1.5, 4.5), tuple(color), z))

    def update(self, dt: float, hands: list = None, vortex_center: Point | None = None, vortex_strength: float = 0.0):
        # Limit deflection points to palm center and index tip only to save CPU cycles
        deflect_pts = []
        if hands:
            for h in hands:
                deflect_pts.append(h.palm_center)
                deflect_pts.append(h.index_tip)

        # In-place update: rotate through the deque once, discard dead particles.
        # Avoids allocating a new Python list + deque every frame (was the old alive=[...] pattern).
        n = len(self.items)
        for _ in range(n):
            p = self.items.popleft()
            p.life -= dt
            if p.life <= 0:
                continue  # discard — not re-appended

            # Apply vortex swirl pull using squared distance checks to skip math.sqrt
            if vortex_center is not None and vortex_strength != 0.0:
                dx = p.x - vortex_center.x
                dy = p.y - vortex_center.y
                dist2 = dx * dx + dy * dy
                if dist2 > 64.0:  # 8.0^2
                    dist = math.sqrt(dist2)
                    tx = -dy / dist
                    ty = dx / dist
                    # Spiral pull inward
                    px_dir = -dx / dist
                    py_dir = -dy / dist

                    swirl_accel = vortex_strength * p.z
                    pull_accel = vortex_strength * 0.3 * p.z

                    p.vx += (tx * swirl_accel + px_dir * pull_accel) * dt
                    p.vy += (ty * swirl_accel + py_dir * pull_accel) * dt

            # Apply repulsive force from hand landmarks
            if deflect_pts:
                for pt in deflect_pts:
                    dx = p.x - pt.x
                    dy = p.y - pt.y
                    dist2 = dx * dx + dy * dy
                    if dist2 < 2025.0:  # 45.0^2
                        dist = math.sqrt(dist2)
                        push = (1.0 - dist / 45.0) * 320.0  # Repulsive push force
                        if dist > 1e-3:
                            # scale force by depth z
                            p.vx += (dx / dist) * push * p.z * dt
                            p.vy += (dy / dist) * push * p.z * dt

            p.x += p.vx * dt
            p.y += p.vy * dt
            p.vx *= 0.985
            p.vy *= 0.985
            p.vy += self.gravity * p.z * dt
            self.items.append(p)

    def render(self, layer):
        for p in self.items:
            # Sinusoidal fade-out easing to eliminate hard edge pops
            life_ratio = max(0.0, min(1.0, p.life / p.max_life))
            alpha = math.sin(life_ratio * math.pi / 2.0)

            # Sizing and opacity scales based on depth factor z
            rad = max(1, int(p.radius * p.z * alpha))
            brightness_scale = 0.45 + 0.55 * (p.z - 0.4) / 0.8
            c = tuple(int(v * alpha * brightness_scale) for v in p.color)
            # LINE_8 is ~2x faster than LINE_AA for filled circles;
            # at radii 1-4px the antialiasing difference is invisible.
            cv2.circle(layer, (int(p.x), int(p.y)), rad, c, -1, cv2.LINE_8)

