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


class ParticleSystem:
    def __init__(self, max_particles=900, gravity=8.0):
        self.max_particles = max_particles
        self.gravity = gravity
        self.items: deque[Particle] = deque(maxlen=max_particles)

    def clear(self):
        self.items.clear()

    def spawn_ring(self, center: Point, radius: float, color, count: int, speed=90.0):
        for _ in range(count):
            a = random.random() * math.tau
            p = polar(center, radius + random.uniform(-8, 8), a)
            outward = random.uniform(0.35, 1.0)
            vx = math.cos(a) * speed * outward + random.uniform(-30, 30)
            vy = math.sin(a) * speed * outward + random.uniform(-30, 30)
            life = random.uniform(0.25, 0.85)
            self.items.append(Particle(p.x, p.y, vx, vy, life, life, random.uniform(2.0, 5.5), tuple(color)))

    def spawn_burst(self, center: Point, color, count: int, speed=160.0):
        for _ in range(count):
            a = random.random() * math.tau
            s = random.uniform(speed * 0.2, speed)
            life = random.uniform(0.18, 0.75)
            self.items.append(Particle(center.x, center.y, math.cos(a)*s, math.sin(a)*s, life, life, random.uniform(2,7), tuple(color)))

    def spawn_snow(self, center: Point, radius: float, color, count: int):
        for _ in range(count):
            a = random.random() * math.tau
            r = random.uniform(0, radius)
            p = polar(center, r, a)
            vx = math.cos(a) * random.uniform(5, 25) + random.uniform(-10, 10)
            vy = random.uniform(15, 45)
            life = random.uniform(0.4, 1.3)
            self.items.append(Particle(p.x, p.y, vx, vy, life, life, random.uniform(1.5, 4.5), tuple(color)))

    def update(self, dt: float, hands: list = None):
        alive = []
        
        # Precompute key deflection points for speed
        deflect_pts = []
        if hands:
            for h in hands:
                deflect_pts.append(h.palm_center)
                deflect_pts.append(h.index_tip)
                deflect_pts.append(h.middle_tip)
                deflect_pts.append(h.ring_tip)
                deflect_pts.append(h.pinky_tip)
                deflect_pts.append(h.thumb_tip)
                deflect_pts.append(h.wrist)

        for p in self.items:
            p.life -= dt
            if p.life <= 0:
                continue

            # Apply repulsive force from hand landmarks
            if deflect_pts:
                for pt in deflect_pts:
                    dx = p.x - pt.x
                    dy = p.y - pt.y
                    dist = math.hypot(dx, dy)
                    if dist < 45.0:
                        push = (1.0 - dist / 45.0) * 320.0  # Repulsive push force
                        if dist > 1e-3:
                            p.vx += (dx / dist) * push * dt
                            p.vy += (dy / dist) * push * dt

            p.x += p.vx * dt
            p.y += p.vy * dt
            p.vx *= 0.985
            p.vy *= 0.985
            p.vy += self.gravity * dt
            alive.append(p)
        self.items = deque(alive, maxlen=self.max_particles)

    def render(self, layer):
        for p in self.items:
            alpha = max(0.0, p.life / p.max_life)
            r = max(1, int(p.radius * alpha))
            c = tuple(int(v * alpha) for v in p.color)
            cv2.circle(layer, (int(p.x), int(p.y)), r, c, -1, cv2.LINE_AA)

