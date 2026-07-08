# Hand Portal Pro 🌌⚡🛡️

A high-performance, real-time computer vision application that translates hand gestures into interactive, cinematic visual effects (VFX) directly onto your webcam feed using **Python**, **OpenCV**, and **MediaPipe**.

Featuring vectorized custom particle systems, real-time screen-space shockwave refractions, and robust hysteresis-based gesture tracking.

---

## ✨ Features & Cinematic Powers

*   🌌 **Portal (`portal`)**: Open palm triggers multi-ring rotating geometric runes with orbital particles.
*   🔥 **Chakra Orb (`chakra`)**: A tight pinch or closed fist charges a dense, vibrating energy orb.
*   ⚡ **Lightning (`lightning`)**: Pointing your index finger draws a continuous trail and strikes dynamic, branching bolts.
*   ❄️ **Frost Shield (`frost`)**: A V-sign (two fingers) projects a rotating crystalline 6-pointed snowflake shield with falling snow.
*   ⚔️ **Slash Blade (`slash`)**: A flat hand (blade hand) swipe fires a crescent neon energy slice, shooting sparks perpendicular to your motion.
*   🛡️ **Forcefield (`shield`)**: Putting both hands up forms a large, interlocked hexagonal defensive shield.
*   🌀 **Dimension Gate (`dimension`)**: Two open palms tear open a warping rectangular star-gate that distorts the space around it.

---

## ⚙️ Technical Highlights

1.  **High-Performance Vectorization**: Particle physics deflection and boundary forces are computed using optimized **NumPy structure-of-arrays** vector math rather than slow interpreter loops.
2.  **Zero-Allocation Refraction Maps**: The screen-space shockwave pass utilizes preallocated float32 lookup grids (`cv2.remap`) cached by resolution, avoiding 30MB+ garbage collection overhead per frame.
3.  **Hysteresis Filtering**: Gestures are smoothed through a rolling majority-vote filter window (12 frames) with a hysteresis latch, preventing rapid state flickering.
4.  **Exponential Moving Average (EMA) Smoothing**: Coordinates are smoothed to eliminate tracking jitter before being fed to the geometry engines.

---

## 🚀 Setup & Installation

### Prerequisites
*   Python 3.10 or 3.11 (Recommended)
*   A working webcam

### Quick Start
1.  **Clone the Repository**:
    ```bash
    git clone https://github.com/yourusername/hand-portal_pro.git
    cd hand-portal_pro
    ```

2.  **Activate Virtual Environment & Install Dependencies**:
    ```powershell
    # On Windows
    python -m venv .venv
    .venv\Scripts\activate
    cd hand_portal_pro
    pip install -r requirements.txt
    ```

3.  **Run the Application**:
    ```powershell
    python app.py
    ```

---

## ⌨️ Controls Reference

| Key | Action | Description |
| :---: | :--- | :--- |
| **`q`** | Quit | Closes the application. |
| **`d`** | Toggle Debug | Show/Hide hand skeleton tracking and diagnostics HUD. |
| **`r`** | Record Demo | Start or Stop real-time MP4 video recording (saved in `recordings/`). |
| **`a`** | Auto Mode | Automatically swap powers based on your active gesture. |
| **`m`** | Manual Mode | Lock the active power and turn off automatic gesture selection. |
| **`n`** | Next Power | Cycle manually to the next power (turns off Auto Mode). |
| **`b`** | Prev Power | Cycle manually to the previous power (turns off Auto Mode). |
| **`c`** | Clear Screen | Clears all current trails, shockwaves, and particle buffers. |

---

## 📁 Directory Structure

```text
hand_portal_pro/
├── config/
│   └── settings.yaml      # Custom radii, colors, camera options, & shockwaves
├── gestures/
│   └── gesture_engine.py  # Joint straightness heuristics & stable vote filters
├── effects/
│   ├── base.py            # Visual effect abstract lifecycle base
│   ├── common.py          # Midpoint and adaptive radius calculations
│   ├── particles.py       # NumPy-vectorized particle system
│   └── [effect_files].py  # Specific shape/mesh draw calls
├── render/
│   └── compositor.py      # Downsampled glow blurs & shockwave remapping
├── vision/
│   └── hand_tracker.py    # MediaPipe hand tracking & EMA smoothing
└── app.py                 # Main execution & control loop
```
