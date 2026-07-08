from __future__ import annotations

import time
import cv2
import numpy as np

from render.compositor import make_layer, add_glow, apply_refraction, draw_text, BLOOM_QUALITY
from render.camera import CameraManager


class RenderPipeline:
    """Orchestrates effects rendering, refraction, bloom blending, and camera adjustments in stages.
    
    Performance notes:
    - Caller should pre-allocate a layer buffer and pass it via ``layer_buf``.
    - When ``performance_mode`` is True bloom is skipped entirely; only a lightweight
      addWeighted composite is applied.
    - Per-stage timing is printed at ~1 Hz when ``performance_mode`` is True.
    """
    def __init__(self, config: dict):
        self.cfg = config

        # Pipeline enabled flag
        pipeline_cfg = self.cfg.get("pipeline", {})
        self.enabled = bool(pipeline_cfg.get("enabled", True))

        # Performance mode: disables bloom, reduces allocations
        self.performance_mode = bool(self.cfg.get("performance_mode", False))

        # Bloom settings
        bloom_cfg = self.cfg.get("bloom", {})
        self.bloom_enabled = bool(bloom_cfg.get("enabled", False))  # Off by default
        quality_key = bloom_cfg.get("quality", "medium")
        preset = BLOOM_QUALITY.get(quality_key, BLOOM_QUALITY["medium"])
        self.bloom_passes, self.bloom_downsample = preset
        # Allow explicit override of passes / downsample from yaml
        self.bloom_passes = int(bloom_cfg.get("passes", self.bloom_passes))
        self.bloom_downsample = int(bloom_cfg.get("downsample", self.bloom_downsample))

        # Fallback legacy glow settings
        self.glow_strength = float(self.cfg.get("glow_strength", 0.85))
        # Legacy keys override if present
        if "bloom_passes" in self.cfg:
            self.bloom_passes = int(self.cfg["bloom_passes"])
        if "glow_downsample" in self.cfg:
            self.bloom_downsample = int(self.cfg["glow_downsample"])

        # Screen shake config
        shake_cfg = self.cfg.get("camera_shake", {})
        self.camera = CameraManager(enabled=bool(shake_cfg.get("enabled", True)))

        # Per-stage timing state
        self._timing_log_interval = 1.0  # seconds
        self._timing_last_log = 0.0
        self._stage_times: dict[str, float] = {}

    def update(self, dt: float):
        self.camera.update(dt)

    def _log_timing(self):
        """Print per-stage timing to console at ~1 Hz when performance_mode is enabled."""
        now = time.perf_counter()
        if now - self._timing_last_log >= self._timing_log_interval:
            self._timing_last_log = now
            parts = [f"{k}={v*1000:.1f}ms" for k, v in self._stage_times.items()]
            print(f"[PERF] " + " | ".join(parts))

    def process(
        self,
        frame: np.ndarray,
        hands: list,
        gesture,
        effects: dict,
        active_power: str,
        shockwaves: list,
        enable_shockwave: bool,
        t: float,
        layer_buf: np.ndarray | None = None,
    ) -> np.ndarray:
        pm = self.performance_mode

        # --- Stage 1: Emissive scene layer ---
        t0 = time.perf_counter() if pm else 0.0
        if layer_buf is not None:
            layer_buf[:] = 0
            layer = layer_buf
        else:
            layer = make_layer(frame)

        for name, effect in effects.items():
            if name == active_power or getattr(effect, "intensity", 0) > 0.02:
                effect.render(frame, layer, hands, gesture, t)
        if pm:
            self._stage_times["effects"] = time.perf_counter() - t0

        # --- Stage 2: Refraction warping ---
        t0 = time.perf_counter() if pm else 0.0
        if enable_shockwave and shockwaves:
            frame = apply_refraction(frame, shockwaves)
        if pm:
            self._stage_times["refraction"] = time.perf_counter() - t0

        # --- Stage 3: Bloom / emissive composite ---
        t0 = time.perf_counter() if pm else 0.0
        if self.performance_mode:
            # Lightweight: single addWeighted -- no Gaussian blur at all
            cv2.addWeighted(frame, 1.0, layer, 0.7, 0, dst=frame)
        elif self.bloom_enabled:
            frame = add_glow(
                frame, layer,
                strength=self.glow_strength,
                passes=self.bloom_passes,
                downsample_factor=self.bloom_downsample,
            )
        else:
            # Bloom disabled: simple composite, no blur
            cv2.addWeighted(frame, 1.0, layer, 0.85, 0, dst=frame)
        if pm:
            self._stage_times["bloom"] = time.perf_counter() - t0

        # --- Stage 4: Camera / viewport transform ---
        t0 = time.perf_counter() if pm else 0.0
        frame = self.camera.apply(frame)
        if pm:
            self._stage_times["camera"] = time.perf_counter() - t0
            self._log_timing()

        return frame

