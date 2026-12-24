# Magic Hand Portal

[![CI](https://github.com/haseebahmad60/magic-hand-portal/actions/workflows/ci.yml/badge.svg)](https://github.com/haseebahmad60/magic-hand-portal/actions/workflows/ci.yml)

A real-time computer-vision playground that maps hand gestures to visual effects drawn over a webcam feed. The project uses MediaPipe for landmarks, OpenCV for rendering, NumPy for particle calculations, and YAML for configuration.

![Five hand poses, each with its effect](docs/demo.gif)

The demo runs the real gesture engine and effects on synthetic hands. In the app, the effects are drawn over your webcam feed.

## What it does

The application tracks one or two hands, smooths landmark movement, identifies a set of gestures, and activates a matching effect:

- Open palm: rotating portal
- Pinch or closed fist: charged energy orb
- Pointing gesture: lightning trail
- Two raised fingers: frost shield
- Flat-hand swipe: energy slash
- Two open palms: dimension gate
- Any other two-hand pose: forcefield

Automatic mode selects effects from gestures. Manual controls can lock and cycle the current effect.

## Technical approach

- MediaPipe hand landmarks provide the input geometry.
- An exponential moving average reduces landmark jitter.
- A rolling vote with hysteresis reduces rapid gesture switching.
- NumPy arrays update groups of particles without per-particle Python loops.
- OpenCV compositing adds glow and screen-space distortion.
- `config/settings.yaml` keeps camera and effect parameters outside the source.

## Project structure

```text
|-- app.py                    # Camera loop and controls
|-- vision/hand_tracker.py    # Landmark tracking and smoothing
|-- gestures/gesture_engine.py# Gesture classification and stabilization
|-- effects/                  # Effect implementations and particles
|-- render/compositor.py      # Glow and distortion compositing
|-- utils/math2d.py           # Geometry helpers
|-- tools/                    # Synthetic hands and demo renderer
|-- tests/                    # Gesture and effect tests
|-- config/settings.yaml      # Runtime settings
`-- requirements.txt
```

## Setup

Requirements:

- Python 3.10 or 3.11
- A working webcam

```powershell
git clone https://github.com/haseebahmad60/magic-hand-portal.git
cd magic-hand-portal
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python app.py
```

## Controls

| Key | Action |
| --- | --- |
| `q` | Quit |
| `d` | Toggle tracking and diagnostic overlay |
| `r` | Start or stop MP4 recording |
| `a` | Enable automatic gesture selection |
| `m` | Switch to manual effect selection |
| `n` / `b` | Select next or previous effect |
| `c` | Clear active trails and particles |

Recordings are written to a local `recordings/` directory, which is excluded from Git.

## Tests and demo

Both run without a webcam:

```powershell
pip install pytest pillow
python -m pytest
python -m tools.render_demo
```

## Concepts demonstrated

- Real-time camera processing
- Hand landmark geometry and gesture heuristics
- Temporal smoothing and hysteresis
- Modular effect lifecycles
- Vectorized particle updates
- Configuration-driven behavior

## Limitations

- Gesture recognition is heuristic and can vary with lighting, camera position, and hand orientation.
- Performance depends on camera resolution and hardware.
- Effects are rendered in 2D screen space and do not estimate scene depth.
- The tests use synthetic hands, so they do not cover MediaPipe tracking or the camera loop.
