# Object Tracker

A 2-axis pan/tilt object tracking system with computer vision and prediction.

## Project Overview

This project builds a digital twin of a pan/tilt turret that automatically tracks objects using computer vision. The system predicts future positions and controls virtual (and eventually physical) servos.

## Phase 0: PC Simulation (Complete)

Using just your PC and webcam, build the core intelligence before any hardware purchases.

### Features

- **Current Position**: X, Y coordinates of detected target (measured or predicted)
- **Confidence**: Detection confidence score displayed
- **Position Type**: MEASURED (green) or PREDICTED (yellow) indicator
- **Velocity**: X, Y velocity in pixels/second (smoothed with alpha filter α=0.3)
- **Predicted Position**: Future position based on velocity (0.2s lookahead)
- **Virtual Servo Pan/Tilt**: Simulated servo angles (0-180°)
- **Moving Virtual Camera**: Crosshair follows servo motion (not fixed center)
- **Tracking State**: SEARCHING, TRACKING, COASTING, REACQUIRING
- **Consecutive Missed Frames**: Counter showing tracking loss duration
- **Tracking Error**: Current, average, best, and worst error statistics
- **FPS Counter**: Real-time performance monitoring (App FPS + YOLO inference time)
- **ByteTrack Integration**: Persistent object tracking across frames

### Visual Indicators

- 🟢 **Green circle** = detected target (cell phone via YOLO)
- 🟡 **Yellow circle** = predicted/coasting target (tracking maintained during brief loss)
- 🔴 **Red circle** = predicted future target  
- ➕ **White crosshair** = where the virtual camera is pointing (moves with servos)
- 📊 **Servo gauges** = visual representation of pan/tilt angles
- 🟣 **Purple circle** = virtual slingshot origin (bottom center)
- 🟧 **Orange circle** = simulated projectile (during launch animation)

### Slingshot Simulation

The virtual slingshot uses the phone's apparent bounding-box height as a relative proximity signal:

| Proximity | Behavior |
|-----------|----------|
| 0.0-0.84 | IDLE - waiting for close approach |
| 0.85+ (held 0.12s) | CHARGING → READY → RELEASED |
| After release | COOLDOWN (1.5s) |
| After cooldown | IDLE (requires moving away first) |

**Test sequence:**
1. Start without phone → SEARCHING
2. Bring phone close to camera → proximity increases
3. Hold phone at trigger distance → automatic release
4. Move phone away → rearming enabled
5. Repeat → new release event

### Setup

```bash
pip install -r requirements.txt
python tracker.py
```

### Command Line Options

```bash
# Track cell phone (default)
python tracker.py

# Track bottle (class 39) instead
python tracker.py --target-class 39

# Debug mode: show target-class detections on screen
python tracker.py --debug

# Combine options
python tracker.py --target-class 39 --confidence 0.30 --debug
```

### Controls

- YOLO detects the specified target class
- Press **ESC** to exit

### Common COCO Class IDs

| Class ID | Object |
| --- | --- |
| 0 | Person |
| 32 | Sports ball |
| 39 | Bottle |
| 41 | Cup |
| 67 | Cell phone (default) |

## Shopping List (Phase 1+)

### Required

| Item | Approx |
| --- | --- |
| MG996R Servos (2x) | $20 |
| Pan/Tilt Bracket | $10 |
| External 5V Supply | $10 |
| Servo Driver PCA9685 | $8 |

**Total: ~$50**

### Nice To Have

| Item | Approx |
| --- | --- |
| Raspberry Pi Camera V3 | $25 |
| Laser Pointer Module | $5 |

## Software Roadmap

### Phase 0: PC Simulation ✅

- [x] Webcam feed with OpenCV
- [x] **YOLOv8 detection** (cell phone class)
- [x] **ByteTrack integration** for persistent object tracking
- [x] Velocity estimation with alpha smoothing (α=0.3)
- [x] Future position prediction (0.2s lookahead)
- [x] Virtual pan/tilt servo simulation
- [x] **Moving virtual camera** (crosshair tracks with servos)
- [x] **Tracking error feedback** (current, avg, best, worst)
- [x] **FPS counter** for performance monitoring
- [x] **Full-range control** (±90° servo angles, 1:1 screen mapping)
- [x] **1080p resolution** for better small object tracking
- [x] **Grace period** for temporary detection loss (15 frames ≈ 0.5s)
- [x] **Configurable target class** via command line
- [x] **Debug mode** showing target-class detections with track IDs
- [x] **Dynamic resolution** detection
- [x] **Velocity decay** during tracking loss
- [x] **Predictive tracking** - camera leads target
- [x] **Target association** - closest to predicted position
- [x] **Coasting visualization** - yellow during predicted tracking
- [x] **Tracking state display** (SEARCHING/TRACKING/COASTING/REACQUIRING)
- [x] **Confidence display** with position type indicator
- [x] **Non-recursive prediction** - prevents drift during coasting
- [x] **Full-frame reacquisition** after target loss

### Phase 1: Virtual Slingshot Simulation ✅

- [x] Relative proximity estimation from bounding-box height
- [x] Virtual spring compression and potential energy calculation
- [x] Automatic release after proximity threshold sustained
- [x] 2D projectile animation with gravity
- [x] Cooldown and rearming thresholds
- [x] On-screen energy and launch status panel

### Phase 2: Hardware Integration (Next)

- [ ] Connect PCA9685 servo driver
- [ ] Replace VirtualServo with real hardware control
- [ ] Test with MG996R servos
- [ ] Tune PID control for smooth tracking

### Phase 2: Advanced Tracking (Future)

- [ ] Implement PID control loop
- [ ] Deploy on Raspberry Pi

## Tech Stack

| Tool | Purpose |
| --- | --- |
| OpenCV | Computer vision |
| YOLOv8 | Object detection (cell phone) |
| Ultralytics | YOLO Python package |
| Python | Main programming language |
| NumPy | Math calculations |
| Matplotlib | Graphs/statistics |

## File Structure

```
Object_Tracker/
├── tracker.py                # Main tracking application
├── slingshot_simulation.py   # Virtual slingshot physics simulation
├── yolov8n.pt                # YOLOv8 nano model (6.5MB)
├── requirements.txt          # Python dependencies
└── README.md               # This file
```

## Model Download

The `yolov8n.pt` model file is included in the repository. If you need to redownload it:

```bash
# Download manually if SSL issues occur
curl -L -o yolov8n.pt "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov8n.pt"
```

## License

Apache License 2.0 - OpenCV is completely free for personal, educational, hobby, and commercial use.
YOLOv8 uses AGPL-3.0 license for open-source use.