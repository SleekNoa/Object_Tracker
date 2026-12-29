#!/usr/bin/env python3
"""
Object Tracker - Phase 0 PC Simulation

Track objects using YOLOv8 with ByteTrack.
Display virtual pan/tilt servo simulation with prediction.

Features:
- Current Position: X, Y (measured or predicted)
- Velocity: X, Y (smoothed with alpha filter)
- Predicted Position: X, Y
- Virtual Servo Pan/Tilt angles
- Moving virtual camera (crosshair follows servos)
- Tracking error with statistics (current, avg, best, worst)
- FPS counter
- Tracking state (SEARCHING, TRACKING, COASTING, REACQUIRING)
"""

import cv2
import numpy as np
import time
from ultralytics import YOLO
from slingshot_simulation import SlingshotSimulation


class VirtualServo:
    """Simulates a pan/tilt servo with angle limits."""
    
    def __init__(self, name, min_angle=0, max_angle=180, initial_angle=90, smoothing=0.3):
        self.name = name
        self.min_angle = min_angle
        self.max_angle = max_angle
        self.angle = initial_angle
        self.smoothing = smoothing
    
    def update(self, target_angle):
        """Update servo angle with smoothing."""
        self.angle = self.angle + (target_angle - self.angle) * self.smoothing
        self.angle = max(self.min_angle, min(self.max_angle, self.angle))
        return self.angle
    
    def draw_gauge(self, frame, x, y):
        """Draw a visual gauge for the servo angle."""
        gauge_width = 150
        gauge_height = 20
        
        cv2.rectangle(frame, (x, y), (x + gauge_width, y + gauge_height), (50, 50, 50), -1)
        cv2.rectangle(frame, (x, y), (x + gauge_width, y + gauge_height), (200, 200, 200), 1)
        
        fill_width = int((self.angle - self.min_angle) / (self.max_angle - self.min_angle) * gauge_width)
        cv2.rectangle(frame, (x, y), (x + fill_width, y + gauge_height), (0, 255, 0), -1)
        
        cv2.putText(frame, f"{self.name}: {int(self.angle)}°", (x + gauge_width + 10, y + 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)


class ObjectTracker:
    """Tracks objects using YOLO with ByteTrack and predicts their future position."""
    
    # Tracking states
    SEARCHING = 0
    TRACKING = 1
    COASTING = 2
    REACQUIRING = 3
    
    def __init__(self, camera_index=0, target_class=67, target_confidence=0.25, debug_mode=False):
        self.cap = cv2.VideoCapture(camera_index)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        
        # Load YOLO model with ByteTrack
        self.model = YOLO("yolov8n.pt")
        self.target_class = target_class  # Default: 67 = cell phone
        self.target_confidence = target_confidence
        self.debug_mode = debug_mode
        
        # Virtual slingshot simulation
        self.slingshot = SlingshotSimulation(
            reference_height_px=220,
            max_compression_m=0.30,
            spring_constant=120.0,
            virtual_ball_mass_kg=0.020,
            trigger_proximity=0.85,
            rearm_proximity=0.65,
            trigger_hold_seconds=0.12,
            cooldown_seconds=1.5
        )

        # Last genuine phone bounding-box height
        self.last_detection_height = 0
        
        # Additional initialization variables
        self.inference_time = 0.0
        self.last_detection_time = None
        self.max_coast_seconds = 0.5
        self.detections_info = []
        
        # Tracking state
        self.prev_x = None
        self.prev_y = None
        self.prev_time = None
        self.vx = 0.0
        self.vy = 0.0
        self.tracking_state = self.SEARCHING
        self.track_id = None  # ByteTrack ID for persistent tracking
        
        # Virtual servos
        self.pan_servo = VirtualServo("Pan", 0, 180, 90, smoothing=0.3)
        self.tilt_servo = VirtualServo("Tilt", 0, 180, 90, smoothing=0.3)
        
        # Frame center
        self.center_x = 640
        self.center_y = 360
        
        # Virtual camera offsets
        self.virtual_pan_offset = 0
        self.virtual_tilt_offset = 0
        
        # Tracking error statistics
        self.error_history = []
        self.max_history = 100
        
        # Grace period for tracking loss (0.5 seconds at ~30 FPS)
        self.target_lost_frames = 0
        
        # Last known target position
        self.last_x = None
        self.last_y = None
        self.last_radius = None
        self.last_confidence = 0
        
        # Prediction for leading target
        self.predicted_x = None
        self.predicted_y = None
        
        # Position type indicator (local variable used in run loop)
    
    def detect_object(self, frame):
        start_time = time.perf_counter()

        results = self.model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            classes=[self.target_class],
            conf=self.target_confidence,
            imgsz=640,
            verbose=False
        )

        self.inference_time = (time.perf_counter() - start_time) * 1000

        detections = []
        self.detections_info = []

        if not results or results[0].boxes is None:
            return None, None, None, frame, 0, False, 0.0

        boxes = results[0].boxes

        for box in boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()

            x = int((x1 + x2) / 2)
            y = int((y1 + y2) / 2)

            width = int(x2 - x1)
            height = int(y2 - y1)

            radius = int(max(width, height) / 2)
            area = width * height

            confidence = float(box.conf[0].item())

            track_id = None
            if box.id is not None:
                track_id = int(box.id[0].item())

            detections.append({
                "x": x,
                "y": y,
                "radius": radius,
                "width": width,
                "height": height,
                "area": area,
                "confidence": confidence,
                "track_id": track_id,
                "box": (int(x1), int(y1), int(x2), int(y2))
            })

            # Store for debug panel
            label = self.model.names.get(self.target_class, "Phone")
            self.detections_info.append(
                (self.target_class, confidence, x, y, area, label, track_id)
            )

            if self.debug_mode:
                cv2.rectangle(
                    frame,
                    (int(x1), int(y1)),
                    (int(x2), int(y2)),
                    (255, 180, 0),
                    2
                )

                label = f"Phone {confidence:.2f}"
                if track_id is not None:
                    label += f" ID:{track_id}"

                cv2.putText(
                    frame,
                    label,
                    (int(x1), max(20, int(y1) - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 180, 0),
                    2
                )

        if not detections:
            return None, None, None, frame, 0, False, 0.0

        # --------------------------------------------------
        # PRIORITY 1: Preserve the existing ByteTrack ID
        # --------------------------------------------------
        if self.track_id is not None:
            matching = [
                detection for detection in detections
                if detection["track_id"] == self.track_id
            ]

            if matching:
                selected = max(
                    matching,
                    key=lambda detection: detection["confidence"]
                )

                self.last_detection_height = selected["height"]

                return (
                    selected["x"],
                    selected["y"],
                    selected["radius"],
                    frame,
                    selected["area"],
                    True,
                    selected["confidence"]
                )

        # --------------------------------------------------
        # PRIORITY 2: Reacquire using spatial association
        # --------------------------------------------------

        searching = self.tracking_state in (
            self.SEARCHING,
            self.REACQUIRING
        )

        lost_long_enough = self.target_lost_frames >= 3

        use_full_frame = searching or lost_long_enough

        selected = None

        if use_full_frame:
            # During reacquisition, do not reject a visible phone
            # just because it is far from its previous position.
            selected = max(
                detections,
                key=lambda detection: (
                    detection["confidence"] * 0.7
                    + min(detection["area"], 100000) / 100000 * 0.3
                )
            )

        else:
            # During normal tracking, prefer detections near the
            # previous target location.
            reference_x = self.last_x
            reference_y = self.last_y

            if reference_x is None or reference_y is None:
                selected = max(
                    detections,
                    key=lambda detection: detection["confidence"]
                )
            else:
                candidates = []

                for detection in detections:
                    distance = (
                        (detection["x"] - reference_x) ** 2
                        + (detection["y"] - reference_y) ** 2
                    ) ** 0.5

                    if distance <= 350:
                        score = distance - detection["confidence"] * 50
                        candidates.append((score, detection))

                if candidates:
                    candidates.sort(key=lambda item: item[0])
                    selected = candidates[0][1]

        if selected is None:
            return None, None, None, frame, 0, False, 0.0

        self.last_detection_height = selected["height"]

        # Adopt the newly selected track ID. It may differ from
        # the original ID after ByteTrack loses and recreates a track.
        self.track_id = selected["track_id"]

        return (
            selected["x"],
            selected["y"],
            selected["radius"],
            frame,
            selected["area"],
            True,
            selected["confidence"]
        )
    
    def calculate_velocity(self, x, y, is_valid_detection=True):
        """Calculate smoothed velocity from genuine detections only."""

        current_time = time.perf_counter()
        dt = 0.0

        if not is_valid_detection:
            self.vx *= 0.90
            self.vy *= 0.90
            return self.vx, self.vy, dt

        if self.prev_time is not None:
            dt = current_time - self.prev_time

        # A long gap means the old velocity is no longer reliable.
        if self.prev_time is None or dt <= 0 or dt >= 0.5:
            self.vx = 0.0
            self.vy = 0.0

        elif self.prev_x is not None and self.prev_y is not None:
            raw_vx = (x - self.prev_x) / dt
            raw_vy = (y - self.prev_y) / dt

            alpha = 0.3

            self.vx = alpha * raw_vx + (1 - alpha) * self.vx
            self.vy = alpha * raw_vy + (1 - alpha) * self.vy

        self.prev_x = x
        self.prev_y = y
        self.prev_time = current_time

        return self.vx, self.vy, dt
    
    def predict_position(self, x, y, vx, vy, prediction_time=0.2):
        """Predict future position based on velocity."""
        future_x = x + vx * prediction_time
        future_y = y + vy * prediction_time
        return int(future_x), int(future_y)
    
    def update_servos(self, target_x, target_y):
        """Update virtual servo angles to track target."""
        # Use predicted position for leading the target
        if self.predicted_x is not None and self.predicted_y is not None:
            track_x = self.predicted_x
            track_y = self.predicted_y
        else:
            track_x = target_x
            track_y = target_y
        
        cam_x = self.center_x + self.virtual_pan_offset
        cam_y = self.center_y + self.virtual_tilt_offset
        
        error_x = track_x - cam_x
        error_y = track_y - cam_y
        
        pan_angle = 90 - (error_x / self.center_x) * 90
        tilt_angle = 90 + (error_y / self.center_y) * 90
        
        pan_angle = np.clip(pan_angle, 0, 180)
        tilt_angle = np.clip(tilt_angle, 0, 180)
        
        new_pan = self.pan_servo.update(pan_angle)
        new_tilt = self.tilt_servo.update(tilt_angle)
        
        self.virtual_pan_offset = -((new_pan - 90) / 90.0) * self.center_x
        self.virtual_tilt_offset = ((new_tilt - 90) / 90.0) * self.center_y
        
        return new_pan, new_tilt
    
    def draw_crosshair(self, frame, x, y, size=40, color=(0, 255, 0)):
        """Draw crosshair at specified position."""
        cv2.line(frame, (x - size, y), (x + size, y), color, 2)
        cv2.line(frame, (x, y - size), (x, y + size), color, 2)
        cv2.circle(frame, (x, y), 3, color, -1)
    
    def _draw_detection_panel(self, frame):
        """Draw on-screen detection information panel."""
        panel_x = 800
        panel_y = 30
        cv2.putText(frame, "All Detections:", (panel_x, panel_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        
        for i, (cls, conf, cx, cy, area, label, track_id) in enumerate(self.detections_info[:8]):
            color = (0, 255, 0) if cls == self.target_class else (150, 150, 150)
            track_str = f" ID:{track_id}" if track_id else ""
            cv2.putText(frame, f"{label}: {conf:.2f}{track_str}", (panel_x, panel_y + 20 + i * 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
    
    def run(self):
        """Main tracking loop."""
        target_name = self.model.names.get(
            self.target_class,
            f"class {self.target_class}"
        )

        print("Object Tracker - Phase 0 PC Simulation (YOLOv8 + ByteTrack)")
        print("Press ESC to exit")
        print(
            f"Target class: {self.target_class} ({target_name}), "
            f"Confidence threshold: {self.target_confidence}"
        )
        if self.debug_mode:
            print("DEBUG MODE: Showing target-class detections")
        print("-" * 50)
        
        frame_count = 0
        start_time = time.time()
        last_frame_time = time.perf_counter()
        
        while True:
            ret, frame = self.cap.read()
            if not ret:
                print("Failed to grab frame")
                break
            
            frame_time = time.perf_counter()
            frame_dt = frame_time - last_frame_time
            last_frame_time = frame_time

            height, width = frame.shape[:2]
            self.center_x = width // 2
            self.center_y = height // 2
            
            frame_count += 1
            
            # Detect object using YOLO with ByteTrack
            x, y, radius, frame, area, is_valid, confidence = self.detect_object(frame)
            
            # Update tracking state
            current_time = time.time()

            if is_valid:
                # A genuine detection has been obtained.
                self.target_lost_frames = 0
                self.tracking_state = self.TRACKING

                self.last_x = x
                self.last_y = y
                self.last_radius = radius
                self.last_confidence = confidence
                self.last_detection_time = time.time()

                is_measured = True

            else:
                # No genuine detection this frame.
                self.target_lost_frames += 1
                is_measured = False

                if self.last_detection_time is None:
                    self.tracking_state = self.SEARCHING

                    x = None
                    y = None
                    radius = None

                    self.predicted_x = None
                    self.predicted_y = None

                    elapsed = float("inf")

                else:
                    elapsed = time.time() - self.last_detection_time

                if (
                    self.last_x is not None
                    and self.last_y is not None
                    and elapsed <= self.max_coast_seconds
                ):
                    # Temporarily estimate the target position using
                    # the last genuine measurement and current velocity.
                    self.tracking_state = self.COASTING

                    x = int(self.last_x + self.vx * elapsed)
                    y = int(self.last_y + self.vy * elapsed)

                    radius = self.last_radius

                else:
                    # Stop following stale predictions and search again.
                    self.tracking_state = self.REACQUIRING

                    x = None
                    y = None
                    radius = None

                    self.predicted_x = None
                    self.predicted_y = None

                    self.track_id = None

                    self.vx = 0.0
                    self.vy = 0.0

                    # Clear stale position after a longer period without
                    # a genuine detection.
                    if elapsed > 2.0:
                        self.last_x = None
                        self.last_y = None
                        self.last_radius = None

                        self.prev_x = None
                        self.prev_y = None
                        self.prev_time = None

                        self.vx = 0.0
                        self.vy = 0.0
            
            # Draw virtual camera crosshair
            cam_x = int(self.center_x + self.virtual_pan_offset)
            cam_y = int(self.center_y + self.virtual_tilt_offset)
            self.draw_crosshair(frame, cam_x, cam_y, color=(255, 255, 255))
            
            # Debug mode: show detection panel
            if self.debug_mode and hasattr(self, 'detections_info'):
                self._draw_detection_panel(frame)
            
            # --------------------------------------------------
            # UPDATE VIRTUAL SLINGSHOT SIMULATION
            # --------------------------------------------------
            
            self.slingshot.update(
                target_x=x if is_measured else None,
                target_y=y if is_measured else None,
                bbox_height=self.last_detection_height,
                measured=is_measured,
                frame_width=width,
                frame_height=height
            )
            
            # Draw virtual slingshot and projectile
            self.slingshot.draw(frame)
            
            # State name for display
            state_names = {self.SEARCHING: "SEARCHING", self.TRACKING: "TRACKING", 
                          self.COASTING: "COASTING", self.REACQUIRING: "REACQUIRING"}
            
            if x is not None and y is not None:
                # Draw target - GREEN for measured, YELLOW for predicted (coasting)
                if is_measured:
                    cv2.circle(frame, (x, y), radius, (0, 255, 0), 2)
                    cv2.circle(frame, (x, y), 5, (0, 255, 0), -1)
                else:
                    # Yellow for predicted/coasting
                    cv2.circle(frame, (x, y), radius, (0, 255, 255), 2)
                    cv2.circle(frame, (x, y), 5, (0, 255, 255), -1)
                
                # Calculate velocity (only updates on real detections)
                vx, vy, dt = self.calculate_velocity(x, y, is_valid_detection=is_measured)
                
                # Calculate tracking error
                error_x = x - cam_x
                error_y = y - cam_y
                tracking_error = np.sqrt(error_x**2 + error_y**2)
                
                # Update error history - only from measured positions
                if is_measured:
                    self.error_history.append(tracking_error)
                    if len(self.error_history) > self.max_history:
                        self.error_history.pop(0)
                
                # Predict future position (from current position)
                future_x, future_y = self.predict_position(x, y, vx, vy, prediction_time=0.2)
                self.predicted_x = future_x
                self.predicted_y = future_y
                
                # Draw predicted position (red circle)
                cv2.circle(frame, (future_x, future_y), 10, (0, 0, 255), 2)
                cv2.circle(frame, (future_x, future_y), 3, (0, 0, 255), -1)
                
                # Update virtual servos
                pan_angle, tilt_angle = self.update_servos(x, y)
                
                # Calculate error statistics
                avg_error = np.mean(self.error_history) if self.error_history else 0
                best_error = min(self.error_history) if self.error_history else 0
                worst_error = max(self.error_history) if self.error_history else 0
                
                # Calculate FPS
                fps = 1.0 / frame_dt if frame_dt > 0 else 0.0
                app_fps = frame_count / max(time.time() - start_time, 0.001)
                
                # Display info panel
                info_y = 30
                cv2.putText(frame, f"Current Position: X={x}, Y={y}", (10, info_y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                display_confidence = confidence if is_measured else self.last_confidence

                cv2.putText(frame, f"Last Detection Confidence: {display_confidence:.2f}", (10, info_y + 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                cv2.putText(frame, f"Position: {'MEASURED' if is_measured else 'PREDICTED'}", (200, info_y + 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255) if not is_measured else (0, 255, 0), 2)
                cv2.putText(frame, f"Velocity: X={vx:.1f}, Y={vy:.1f} px/s", (10, info_y + 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                cv2.putText(frame, f"Predicted Position: X={future_x}, Y={future_y}", (10, info_y + 75),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                
                # Display tracking state
                cv2.putText(frame, f"State: {state_names[self.tracking_state]}", (10, info_y + 100),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
                cv2.putText(frame, f"Missed Frames: {self.target_lost_frames}", (200, info_y + 100),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 2)
                cv2.putText(frame, f"Tracking Error: {int(tracking_error)} px", (10, info_y + 125),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
                cv2.putText(frame, f"Avg/Best/Worst: {int(avg_error)}/{int(best_error)}/{int(worst_error)} px", (10, info_y + 150),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
                
                # Display FPS
                cv2.putText(
                    frame,
                    f"Frame FPS: {fps:.1f} | Average FPS: {app_fps:.1f}",
                    (10, info_y + 175),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (200, 200, 255),
                    2
                )

                cv2.putText(
                    frame,
                    f"YOLO ms: {self.inference_time:.1f}",
                    (10, info_y + 195),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (200, 200, 200),
                    1
                )
                
                # Draw servo gauges
                self.pan_servo.draw_gauge(frame, 10, info_y + 215)
                self.tilt_servo.draw_gauge(frame, 10, info_y + 240)
            else:
                if self.tracking_state == self.REACQUIRING:
                    status_text = "REACQUIRING - Searching Full Frame"
                    status_color = (0, 165, 255)

                elif self.tracking_state == self.COASTING:
                    status_text = "COASTING - Estimating Position"
                    status_color = (0, 255, 255)

                elif self.tracking_state == self.TRACKING:
                    status_text = "TRACKING"
                    status_color = (0, 255, 0)

                else:
                    status_text = "SEARCHING"
                    status_color = (255, 180, 0)

                cv2.putText(
                    frame,
                    status_text,
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    status_color,
                    2
                )
            
            cv2.imshow("Object Tracker - Phase 0", frame)
            
            if cv2.waitKey(1) == 27:
                break
        
        self.cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Object Tracker - Phase 0 PC Simulation")
    parser.add_argument("--target-class", type=int, default=67, 
                        help="COCO class ID to track (default: 67 = cell phone)")
    parser.add_argument("--confidence", type=float, default=0.25,
                        help="Minimum confidence threshold (default: 0.25)")
    parser.add_argument("--debug", action="store_true",
                        help="Show all YOLO detections on screen")
    parser.add_argument("--camera", type=int, default=0,
                        help="Camera index (default: 0)")
    
    args = parser.parse_args()
    
    tracker = ObjectTracker(
        camera_index=args.camera,
        target_class=args.target_class,
        target_confidence=args.confidence,
        debug_mode=args.debug
    )
    tracker.run()