from __future__ import annotations

import time
import random
from pathlib import Path

import cv2
import numpy as np
import yaml

from vision.hand_tracker import HandTracker
from gestures.gesture_engine import GestureEngine
from render.compositor import make_layer, add_glow, draw_text, apply_refraction
from render.pipeline import RenderPipeline
from effects.portal import PortalEffect
from effects.chakra import ChakraOrbEffect
from effects.lightning import LightningEffect
from effects.shield import ShieldEffect
from effects.dimension import DimensionGateEffect
from effects.frost_shield import FrostShieldEffect
from effects.slash import SlashEffect
from effects.common import get_effect_center


ROOT = Path(__file__).parent


def load_cfg():
    with open(ROOT / "config" / "settings.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def hand_skeleton(frame, hands):
    # Minimal custom skeleton, avoids relying on mp drawing utils.
    chains = [
        [0, 1, 2, 3, 4], [0, 5, 6, 7, 8], [0, 9, 10, 11, 12], [0, 13, 14, 15, 16], [0, 17, 18, 19, 20], [5, 9, 13, 17]
    ]
    for h in hands:
        for chain in chains:
            for a, b in zip(chain, chain[1:]):
                cv2.line(frame, h.landmarks[a].as_int(), h.landmarks[b].as_int(), (50, 220, 120), 1, cv2.LINE_AA)
        for p in h.landmarks:
            cv2.circle(frame, p.as_int(), 2, (255, 255, 255), -1, cv2.LINE_AA)


def choose_auto_power(gesture_name: str, hands_count: int) -> str:
    if hands_count >= 2 and gesture_name == "two_open_hands":
        return "dimension"
    if hands_count >= 2:
        return "shield"
    if gesture_name == "open_palm":
        return "portal"
    if gesture_name in {"pinch", "fist"}:
        return "chakra"
    if gesture_name == "point":
        return "lightning"
    if gesture_name == "two_fingers":
        return "frost"
    if gesture_name == "slash":
        return "slash"
    return "portal"


def main():
    cfg = load_cfg()
    cam_cfg = cfg.get("camera", {})
    render_cfg = cfg.get("render", {})
    controls = cfg.get("controls", {})
    power_cfg = cfg.get("powers", {})

    cap = cv2.VideoCapture(int(cam_cfg.get("index", 0)))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(cam_cfg.get("width", 1280)))
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(cam_cfg.get("height", 720)))

    if not cap.isOpened():
        raise RuntimeError("Could not open webcam. Check camera permissions or camera index in config/settings.yaml")

    tracker = HandTracker(**cfg.get("mediapipe", {}))
    gestures = GestureEngine(stability_frames=4)

    effects = {
        "portal": PortalEffect(power_cfg.get("portal", {})),
        "chakra": ChakraOrbEffect(power_cfg.get("chakra", {})),
        "lightning": LightningEffect(power_cfg.get("lightning", {})),
        "shield": ShieldEffect(power_cfg.get("shield", {})),
        "dimension": DimensionGateEffect(power_cfg.get("dimension", {})),
        "frost": FrostShieldEffect(power_cfg.get("frost", {})),
        "slash": SlashEffect(power_cfg.get("slash", {})),
    }
    power_names = list(effects.keys())
    current_idx = power_names.index(power_cfg.get("default_power", "portal")) if power_cfg.get("default_power", "portal") in power_names else 0
    auto_mode = bool(power_cfg.get("auto_mode", True))
    show_debug = bool(render_cfg.get("show_debug", True))
    bloom_passes = int(render_cfg.get("bloom_passes", 2))
    glow_strength = float(render_cfg.get("glow_strength", 0.85))
    glow_downsample = int(render_cfg.get("glow_downsample", 4))
    enable_shockwave = bool(render_cfg.get("enable_shockwave", True))

    # Initialize Render Pipeline
    pipeline = RenderPipeline(render_cfg)

    # Recording state variables
    recording_cfg = render_cfg.get("recording", {})
    recording_enabled = bool(recording_cfg.get("enabled", True))
    recording = False
    video_writer = None
    recording_error = None
    save_msg = None
    save_msg_time = 0.0
    rec_filename = None

    shockwaves: list[dict] = []
    last = time.perf_counter()
    fps = 0.0
    win = "Hand Portal Pro - q quit | d debug | n/b power | a auto | m manual"

    # Pre-allocate the emissive layer buffer once (reused every frame)
    _frame_h = int(cam_cfg.get("height", 720))
    _frame_w = int(cam_cfg.get("width", 1280))
    layer_buf = np.zeros((_frame_h, _frame_w, 3), dtype=np.uint8)

    # Initialize active power transitions
    active_power = power_names[current_idx]
    last_active = active_power
    effects[active_power].on_enter()

    # ---- Live profiler ----
    # Toggle with 'p'. Timings are smoothed with EMA (alpha=0.1) so values
    # settle after ~10 frames rather than spiking on every measurement.
    show_profile = bool(render_cfg.get("show_profile", False))
    _ALPHA = 0.1  # EMA smoothing factor
    prof = {
        "capture":   0.0,
        "mediapipe": 0.0,
        "gesture":   0.0,
        "effects":   0.0,
        "pipeline":  0.0,
        "display":   0.0,
        "recording": 0.0,
    }
    _prof_log_last = time.perf_counter()
    _prof_log_interval = 1.0  # seconds between console log lines

    try:
        while True:
            # ---- Stage: Webcam capture ----
            _t0 = time.perf_counter()
            ok, frame = cap.read()
            if not ok:
                break
            if cam_cfg.get("mirror", True):
                frame = cv2.flip(frame, 1)
            if show_profile:
                prof["capture"] = prof["capture"] * (1 - _ALPHA) + (time.perf_counter() - _t0) * 1000 * _ALPHA

            now = time.perf_counter()
            real_dt = now - last
            dt = min(0.05, real_dt)
            last = now
            fps = fps * 0.9 + (1.0 / max(real_dt, 1e-6)) * 0.1
            t = now

            # ---- Stage: MediaPipe hand tracking ----
            _t0 = time.perf_counter()
            hands = tracker.process(frame)
            if show_profile:
                prof["mediapipe"] = prof["mediapipe"] * (1 - _ALPHA) + (time.perf_counter() - _t0) * 1000 * _ALPHA

            # ---- Stage: Gesture recognition ----
            _t0 = time.perf_counter()
            gesture = gestures.classify(hands)
            active_power = choose_auto_power(gesture.stable_name, len(hands)) if auto_mode else power_names[current_idx]
            if show_profile:
                prof["gesture"] = prof["gesture"] * (1 - _ALPHA) + (time.perf_counter() - _t0) * 1000 * _ALPHA

            # Trigger lifecycle callbacks on transitions
            if active_power != last_active:
                effects[last_active].on_exit()
                effects[active_power].on_enter()
                last_active = active_power
                # Keep manual power selection index in sync
                current_idx = power_names.index(active_power)
                # Spawn shockwave on transition if hands are present
                if hands and enable_shockwave:
                    shockwaves.append({
                        "center": get_effect_center(hands),
                        "radius": 10.0,
                        "speed": 850.0,
                        "amplitude": 35.0,
                        "max_amplitude": 35.0,
                        "width": 45.0,
                        "age": 0.0,
                        "lifetime": 0.45
                    })
                # Trigger camera shake on transition
                pipeline.camera.shake(amplitude=8.0, duration=0.30)

            # Update shockwaves
            active_sw = []
            for sw in shockwaves:
                sw["age"] += dt
                if sw["age"] < sw["lifetime"]:
                    sw["radius"] += sw["speed"] * dt
                    progress = sw["age"] / sw["lifetime"]
                    sw["amplitude"] = sw["max_amplitude"] * (1.0 - progress)
                    active_sw.append(sw)
            # Cap at 2 simultaneous shockwaves -- apply_refraction costs O(N*pixels) per wave
            shockwaves = active_sw[-2:]

            # Trigger lightning shockwaves dynamically
            if active_power == "lightning" and hands and enable_shockwave and random.random() < 0.12:
                shockwaves.append({
                    "center": hands[0].index_tip,
                    "radius": 5.0,
                    "speed": 1100.0,
                    "amplitude": 20.0,
                    "max_amplitude": 20.0,
                    "width": 30.0,
                    "age": 0.0,
                    "lifetime": 0.25
                })
                # Trigger camera shake on lightning strike
                pipeline.camera.shake(amplitude=14.0, duration=0.25)

            # Trigger slash shockwaves dynamically
            if active_power == "slash" and hands and enable_shockwave:
                slash_effect = effects["slash"]
                if getattr(slash_effect, "trail", None) and len(slash_effect.trail) >= 2:
                    fresh_points = [p for p, pt in slash_effect.trail if now - pt < 0.05]
                    if len(fresh_points) >= 2 and random.random() < 0.20:
                        shockwaves.append({
                            "center": fresh_points[-1],
                            "radius": 15.0,
                            "speed": 950.0,
                            "amplitude": 25.0,
                            "max_amplitude": 25.0,
                            "width": 35.0,
                            "age": 0.0,
                            "lifetime": 0.35
                        })
                        # Trigger camera shake on slash swing
                        pipeline.camera.shake(amplitude=6.0, duration=0.20)

            # Update camera shake
            pipeline.update(dt)

            # ---- Stage: Effect updates ----
            _t0 = time.perf_counter()
            for name, effect in effects.items():
                # Update all effects, but render active plus fading effects.
                effect.update(dt, hands, gesture)
            if show_profile:
                prof["effects"] = prof["effects"] * (1 - _ALPHA) + (time.perf_counter() - _t0) * 1000 * _ALPHA

            # ---- Stage: Render pipeline ----
            _t0 = time.perf_counter()
            frame = pipeline.process(
                frame=frame,
                hands=hands,
                gesture=gesture,
                effects=effects,
                active_power=active_power,
                shockwaves=shockwaves,
                enable_shockwave=enable_shockwave,
                t=t,
                layer_buf=layer_buf,
            )
            if show_profile:
                prof["pipeline"] = prof["pipeline"] * (1 - _ALPHA) + (time.perf_counter() - _t0) * 1000 * _ALPHA

            if show_debug:
                hand_skeleton(frame, hands)
                mode_str = 'PERF' if pipeline.performance_mode else ('AUTO' if auto_mode else 'MANUAL')
                draw_text(frame, f"Power: {active_power.upper()}  Mode: {mode_str}", (18, 34), .72, 2)
                draw_text(frame, f"Gesture: {gesture.name} (Conf: {gesture.confidence:.2f}, Stable: {gesture.is_stable}) | Hands: {len(hands)}", (18, 64), .58, 1)
                bloom_tag = 'ON' if pipeline.bloom_enabled else 'OFF'
                draw_text(frame, f"FPS: {fps:05.1f} | Bloom: {bloom_tag} | DS: {pipeline.bloom_downsample}x", (18, 92), .58, 1)
                draw_text(frame, "Open palm=Portal | Pinch/Fist=Orb | Point=Lightning | V-Sign=Frost | Flat hand=Slash | Two hands=Shield/Gate", (18, frame.shape[0] - 22), .52, 1)

            # ---- Profiler HUD panel ----
            if show_profile:
                _total = sum(prof.values())
                _px, _py = frame.shape[1] - 270, 30
                _lines = [
                    f"Capture   : {prof['capture']:5.1f} ms",
                    f"MediaPipe : {prof['mediapipe']:5.1f} ms",
                    f"Gesture   : {prof['gesture']:5.1f} ms",
                    f"Effects   : {prof['effects']:5.1f} ms",
                    f"Pipeline  : {prof['pipeline']:5.1f} ms",
                    f"Display   : {prof['display']:5.1f} ms",
                    f"Recording : {prof['recording']:5.1f} ms",
                    f"Total     : {_total:5.1f} ms",
                    f"FPS       : {fps:5.1f}",
                ]
                # Semi-transparent dark background box
                _bx1, _by1 = _px - 8, _py - 18
                _bx2, _by2 = _px + 258, _py + len(_lines) * 18 + 4
                _overlay = frame.copy()
                cv2.rectangle(_overlay, (_bx1, _by1), (_bx2, _by2), (15, 15, 15), -1)
                cv2.addWeighted(_overlay, 0.65, frame, 0.35, 0, dst=frame)
                for _i, _line in enumerate(_lines):
                    _col = (100, 255, 120) if _i < len(_lines) - 2 else (255, 220, 80)
                    cv2.putText(frame, _line, (_px, _py + _i * 18),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 0, 0), 3, cv2.LINE_AA)
                    cv2.putText(frame, _line, (_px, _py + _i * 18),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.48, _col, 1, cv2.LINE_AA)
                # Console log at ~1 Hz
                _now_log = time.perf_counter()
                if _now_log - _prof_log_last >= _prof_log_interval:
                    _prof_log_last = _now_log
                    print(f"[PROFILE] "
                          f"Capture={prof['capture']:.1f}ms "
                          f"MediaPipe={prof['mediapipe']:.1f}ms "
                          f"Gesture={prof['gesture']:.1f}ms "
                          f"Effects={prof['effects']:.1f}ms "
                          f"Pipeline={prof['pipeline']:.1f}ms "
                          f"Display={prof['display']:.1f}ms "
                          f"Recording={prof['recording']:.1f}ms "
                          f"Total={_total:.1f}ms "
                          f"FPS={fps:.1f}")

            # Draw recording HUD overlay
            if recording:
                # Blinking red dot
                if int(time.time() * 2) % 2 == 0:
                    cv2.circle(frame, (frame.shape[1] - 110, 26), 6, (0, 0, 255), -1, cv2.LINE_AA)
                cv2.putText(frame, "REC", (frame.shape[1] - 95, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (235, 245, 255), 2, cv2.LINE_AA)

            if recording_error is not None:
                draw_text(frame, f"ERROR: {recording_error}", (18, 122), 0.58, 1)

            if save_msg is not None:
                if time.time() - save_msg_time < 4.0:
                    draw_text(frame, save_msg, (18, 122), 0.58, 1)
                else:
                    save_msg = None

            # ---- Stage: Recording write ----
            _t0 = time.perf_counter()
            if recording and video_writer is not None:
                video_writer.write(frame)
            if show_profile:
                prof["recording"] = prof["recording"] * (1 - _ALPHA) + (time.perf_counter() - _t0) * 1000 * _ALPHA

            # ---- Stage: Display ----
            _t0 = time.perf_counter()
            cv2.imshow(win, frame)
            key = cv2.waitKey(1) & 0xFF
            if show_profile:
                prof["display"] = prof["display"] * (1 - _ALPHA) + (time.perf_counter() - _t0) * 1000 * _ALPHA
            if key == ord(controls.get("quit", "q")):
                break
            if key == ord(controls.get("debug", "d")):
                show_debug = not show_debug
            if key == ord('p'):
                show_profile = not show_profile
                if show_profile:
                    # Reset accumulators when turning profiler on so stale values don't show
                    for k in prof:
                        prof[k] = 0.0
                    _prof_log_last = time.perf_counter()
            if key == ord(controls.get("next_power", "n")):
                current_idx = (current_idx + 1) % len(power_names)
                auto_mode = False
            if key == ord(controls.get("prev_power", "b")):
                current_idx = (current_idx - 1) % len(power_names)
                auto_mode = False
            if key == ord(controls.get("mode_auto", "a")):
                auto_mode = True
            if key == ord(controls.get("mode_manual", "m")):
                auto_mode = False
            if key == ord(controls.get("clear", "c")):
                for e in effects.values():
                    e.reset()
                effects[active_power].on_enter()  # re-arm entry burst for active effect
            if recording_enabled and key == ord(controls.get("record", "r")):
                if not recording:
                    try:
                        output_dir = ROOT / recording_cfg.get("output_dir", "recordings")
                        output_dir.mkdir(parents=True, exist_ok=True)
                        rec_filename = output_dir / f"recording_{time.strftime('%Y%m%d_%H%M%S')}.mp4"
                        
                        fourcc = cv2.VideoWriter_fourcc(*recording_cfg.get("codec", "mp4v"))
                        fps_val = int(recording_cfg.get("fps", 30))
                        
                        fh, fw = frame.shape[:2]
                        video_writer = cv2.VideoWriter(str(rec_filename), fourcc, fps_val, (fw, fh))
                        
                        if not video_writer.isOpened():
                            recording_error = "Could not initialize VideoWriter"
                            video_writer = None
                            recording = False
                        else:
                            recording = True
                            recording_error = None
                            save_msg = None
                    except Exception as e:
                        recording_error = f"Recording error: {str(e)}"
                        video_writer = None
                        recording = False
                else:
                    if video_writer is not None:
                        video_writer.release()
                        video_writer = None
                    recording = False
                    recording_error = None
                    save_msg = f"Saved: {rec_filename.name}"
                    save_msg_time = time.time()
    finally:
        if video_writer is not None:
            video_writer.release()
        tracker.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

