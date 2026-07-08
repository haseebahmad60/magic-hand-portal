from __future__ import annotations

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# Module-level buffer pool -- allocated once per resolution, reused every frame
# ---------------------------------------------------------------------------
_BUFFER_CACHE: dict = {}   # (h, w) -> (out_buf, small_glow_buf)


def _get_buffers(h: int, w: int, small_h: int, small_w: int):
    """Return pre-allocated (out_buf, small_glow_buf) for this frame size."""
    key = (h, w)
    entry = _BUFFER_CACHE.get(key)
    if entry is None:
        out_buf = np.empty((h, w, 3), dtype=np.uint8)
        small_glow_buf = np.empty((small_h, small_w, 3), dtype=np.uint8)
        _BUFFER_CACHE[key] = (out_buf, small_glow_buf)
        return out_buf, small_glow_buf
    out_buf, small_glow_buf = entry
    if small_glow_buf.shape[:2] != (small_h, small_w):
        small_glow_buf = np.empty((small_h, small_w, 3), dtype=np.uint8)
        _BUFFER_CACHE[key] = (out_buf, small_glow_buf)
    return out_buf, small_glow_buf


# Bloom quality presets: (passes, downsample_factor)
BLOOM_QUALITY: dict = {
    "low":    (1, 8),
    "medium": (2, 4),
    "high":   (2, 2),
}


def make_layer(frame: np.ndarray) -> np.ndarray:
    return np.zeros_like(frame, dtype=np.uint8)


def add_glow(frame, layer, strength=0.8, passes=2, downsample_factor=4):
    """Composite emissive layer onto frame with downsampled Gaussian bloom.

    Optimised: no per-call frame.copy() or small_glow allocation.
    Uses module-level pre-allocated buffers keyed by resolution.
    """
    h, w = frame.shape[:2]

    if downsample_factor <= 1:
        # Full-res fallback -- copy unavoidable here
        out = frame.copy()
        for i in range(max(1, passes)):
            k = 17 + i * 18
            if k % 2 == 0:
                k += 1
            blurred = cv2.GaussianBlur(layer, (k, k), 0)
            cv2.addWeighted(out, 1.0, blurred, strength / (i + 1), 0, dst=out)
        cv2.addWeighted(out, 1.0, layer, 0.6, 0, dst=out)
        return out

    small_w = max(1, w // downsample_factor)
    small_h = max(1, h // downsample_factor)
    out_buf, small_glow_buf = _get_buffers(h, w, small_h, small_w)

    # Downsample emissive layer
    small_layer = cv2.resize(layer, (small_w, small_h), interpolation=cv2.INTER_LINEAR)
    # Zero the reusable glow accumulator in-place (cheap: small buffer)
    small_glow_buf[:] = 0

    for i in range(max(1, passes)):
        k = (17 + i * 18) // downsample_factor
        if k % 2 == 0:
            k += 1
        k = max(3, k)
        blurred = cv2.GaussianBlur(small_layer, (k, k), 0)
        cv2.addWeighted(small_glow_buf, 1.0, blurred, strength / (i + 1), 0, dst=small_glow_buf)

    # Upsample accumulated glow back to full resolution
    glow_up = cv2.resize(small_glow_buf, (w, h), interpolation=cv2.INTER_LINEAR)

    # Write to pre-allocated output buffer -- no new allocation
    np.copyto(out_buf, frame)
    cv2.addWeighted(out_buf, 1.0, glow_up, 1.0, 0, dst=out_buf)
    cv2.addWeighted(out_buf, 1.0, layer, 0.6, 0, dst=out_buf)
    return out_buf


def draw_text(frame, text, pos, scale=0.65, thickness=1):
    x, y = pos
    # Prevent text from clipping off the top or bottom boundaries of the frame
    y = max(15, min(y, frame.shape[0] - 15))
    cv2.putText(frame, text, (x+2, y+2), cv2.FONT_HERSHEY_SIMPLEX, scale, (0,0,0), thickness+3, cv2.LINE_AA)
    cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (235,245,255), thickness, cv2.LINE_AA)

# Module-level cache: keyed by (sh, sw) → (base_gx, base_gy, map_x_buf, map_y_buf)
# We compute the displacement field at REFRAC_SCALE of full resolution then upsample.
# A shockwave envelope is smooth/low-frequency so downsampling is visually transparent,
# but reduces element count from 921,600 to ~14,400 — 64× fewer np.exp/sin/hypot calls.
REFRAC_SCALE = 4  # compute at 1/4 res in each dimension
_REFRAC_CACHE: dict = {}


def _refrac_buffers(full_h: int, full_w: int):
    sh, sw = max(1, full_h // REFRAC_SCALE), max(1, full_w // REFRAC_SCALE)
    buf = _REFRAC_CACHE.get((sh, sw))
    if buf is None:
        gy, gx = np.indices((sh, sw), dtype=np.float32)
        # Scale coordinate grids to full-res pixel space so shockwave parameters
        # (center, radius, width) don't need to be rescaled at call time.
        gx = gx * REFRAC_SCALE
        gy = gy * REFRAC_SCALE
        buf = (gx, gy, np.empty_like(gx), np.empty_like(gy))
        _REFRAC_CACHE[(sh, sw)] = buf
    return buf


def apply_refraction(frame, shockwaves):
    # Pre-filter: bail before any allocation if nothing visible
    active = [sw for sw in shockwaves if sw.get("amplitude", 0.0) > 0.05]
    if not active:
        return frame
    h, w = frame.shape[:2]
    sh, sw_dim = max(1, h // REFRAC_SCALE), max(1, w // REFRAC_SCALE)
    gx, gy, map_x, map_y = _refrac_buffers(h, w)

    # Reset displacement maps to identity in full-res pixel coordinates (in-place)
    np.copyto(map_x, gx)
    np.copyto(map_y, gy)

    for sw in active:
        cx, cy = sw["center"].x, sw["center"].y
        r  = sw["radius"]
        amplitude = sw["amplitude"]
        width = sw["width"]

        dx = gx - cx
        dy = gy - cy
        dist = np.hypot(dx, dy)               # operates on (sh, sw_dim) not (h, w)
        dist_safe = np.where(dist < 1e-4, 1e-4, dist)
        env = np.exp(-((dist - r) / max(1.0, width)) ** 2)
        disp = amplitude * np.sin(dist / 12.0) * env
        map_x += (dx / dist_safe) * disp
        map_y += (dy / dist_safe) * disp

    # Upsample the low-res displacement maps back to full resolution before remap.
    # cv2.resize on float32 is fast; the visual result is identical to full-res computation
    # because shockwave displacement fields are smooth (no sharp edges).
    map_x_full = cv2.resize(map_x, (w, h), interpolation=cv2.INTER_LINEAR)
    map_y_full = cv2.resize(map_y, (w, h), interpolation=cv2.INTER_LINEAR)

    return cv2.remap(frame, map_x_full, map_y_full, cv2.INTER_NEAREST,
                     borderMode=cv2.BORDER_REPLICATE)
