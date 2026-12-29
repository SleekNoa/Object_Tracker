"""
Virtual Slingshot Simulation
2D software-only physics simulation.

Uses apparent target size as a relative proximity estimate.
Does not control any physical launcher.
"""

import math
import time

import cv2


class SlingshotSimulation:

    IDLE = "IDLE"
    CHARGING = "CHARGING"
    READY = "READY"
    RELEASED = "RELEASED"
    COOLDOWN = "COOLDOWN"

    def __init__(
        self,
        reference_height_px=220,
        max_compression_m=0.30,
        spring_constant=120.0,
        virtual_ball_mass_kg=0.020,
        trigger_proximity=0.85,
        rearm_proximity=0.65,
        trigger_hold_seconds=0.12,
        cooldown_seconds=1.5
    ):
        # Apparent-size calibration
        self.reference_height_px = reference_height_px

        # Abstract virtual physics parameters
        self.max_compression_m = max_compression_m
        self.spring_constant = spring_constant
        self.ball_mass = virtual_ball_mass_kg

        # Automatic trigger configuration
        self.trigger_proximity = trigger_proximity
        self.rearm_proximity = rearm_proximity
        self.trigger_hold_seconds = trigger_hold_seconds
        self.cooldown_seconds = cooldown_seconds

        # Simulation state
        self.state = self.IDLE
        self.proximity = 0.0
        self.compression = 0.0
        self.potential_energy = 0.0

        self.near_since = None
        self.cooldown_started = None
        self.armed = True

        # Projectile state
        self.ball_x = 0.0
        self.ball_y = 0.0
        self.ball_vx = 0.0
        self.ball_vy = 0.0
        self.ball_active = False
        self.ball_start_time = None
        self.last_update_time = None

        self.launch_count = 0
        self.last_launch_energy = 0.0
        self.last_launch_time = None

        self.event_log = []

    def reset(self):
        """Reset simulation state and projectile."""

        self.state = self.IDLE
        self.proximity = 0.0
        self.compression = 0.0
        self.potential_energy = 0.0

        self.near_since = None
        self.cooldown_started = None
        self.armed = True

        self.ball_active = False
        self.ball_start_time = None
        self.last_update_time = None

        self.ball_vx = 0.0
        self.ball_vy = 0.0

    def _calculate_energy(self):
        """Calculate virtual spring potential energy."""

        self.compression = (
            self.max_compression_m * self.proximity
        )

        self.potential_energy = (
            0.5
            * self.spring_constant
            * self.compression ** 2
        )

    def _release_projectile(
        self,
        target_x,
        target_y,
        frame_width,
        frame_height,
        current_time
    ):
        """Create a virtual projectile release event."""

        self.state = self.RELEASED

        # Virtual launch position near the bottom-center.
        self.ball_x = frame_width / 2
        self.ball_y = frame_height - 70

        # Aim the simulated projectile toward the detected target.
        dx = target_x - self.ball_x
        dy = target_y - self.ball_y

        distance = math.sqrt(dx * dx + dy * dy)

        if distance < 1:
            distance = 1

        direction_x = dx / distance
        direction_y = dy / distance

        # Energy is converted into simulated kinetic velocity.
        simulated_speed = math.sqrt(
            (2.0 * self.potential_energy) / self.ball_mass
        )

        # Display scaling: physical speed is mapped to pixels/sec.
        pixel_speed = simulated_speed * 18.0

        self.ball_vx = direction_x * pixel_speed
        self.ball_vy = direction_y * pixel_speed

        self.ball_active = True
        self.ball_start_time = current_time
        self.last_update_time = current_time

        self.launch_count += 1
        self.last_launch_energy = self.potential_energy
        self.last_launch_time = current_time

        self.event_log.append({
            "event": "SIMULATED_RELEASE",
            "launch_number": self.launch_count,
            "time": current_time,
            "proximity": self.proximity,
            "compression_m": self.compression,
            "potential_energy_j": self.potential_energy,
            "simulated_speed_m_s": simulated_speed
        })

        print(
            f"[SLINGSHOT] RELEASE #{self.launch_count} | "
            f"Proximity: {self.proximity:.2f} | "
            f"Energy: {self.potential_energy:.3f} J | "
            f"Virtual speed: {simulated_speed:.2f} m/s"
        )

    def update(
        self,
        target_x,
        target_y,
        bbox_height,
        measured,
        frame_width,
        frame_height
    ):
        """Update energy state and virtual projectile."""

        now = time.perf_counter()

        # Update projectile independently of target detection.
        if self.ball_active:
            dt = now - self.last_update_time
            dt = min(max(dt, 0.0), 0.05)

            self.ball_x += self.ball_vx * dt
            self.ball_y += self.ball_vy * dt

            # Simulated gravity.
            gravity = 500.0
            self.ball_vy += gravity * dt

            self.last_update_time = now

            # End animation when it leaves the screen or expires.
            elapsed = now - self.ball_start_time

            if (
                self.ball_x < -50
                or self.ball_x > frame_width + 50
                or self.ball_y < -50
                or self.ball_y > frame_height + 50
                or elapsed > 3.0
            ):
                self.ball_active = False

                self.state = self.COOLDOWN
                self.cooldown_started = now

        # Do not use predicted or coasting positions to charge.
        if not measured or bbox_height <= 0:
            self.near_since = None
            return

        # Convert apparent target size into relative proximity.
        self.proximity = min(
            max(bbox_height / self.reference_height_px, 0.0),
            1.0
        )

        self._calculate_energy()

        # Require the target to move away before another release.
        if not self.armed:
            if self.proximity <= self.rearm_proximity:
                self.armed = True
                self.state = self.IDLE
                self.near_since = None

            return

        # Cooldown after projectile animation finishes.
        if self.state == self.COOLDOWN:
            if (
                self.cooldown_started is not None
                and now - self.cooldown_started >= self.cooldown_seconds
            ):
                self.state = self.IDLE

            return

        # Automatic proximity trigger.
        if self.proximity >= self.trigger_proximity:

            if self.near_since is None:
                self.near_since = now

            held_time = now - self.near_since

            if held_time >= self.trigger_hold_seconds:
                self.state = self.READY

                self._release_projectile(
                    target_x,
                    target_y,
                    frame_width,
                    frame_height,
                    now
                )

                self.armed = False
                self.near_since = None

            else:
                self.state = self.CHARGING

        else:
            self.near_since = None
            self.state = self.IDLE

    def draw(self, frame):
        """Draw simulation data and projectile on the camera frame."""

        height, width = frame.shape[:2]

        # Simulation information panel.
        panel_x = 10
        panel_y = height - 180

        cv2.rectangle(
            frame,
            (panel_x - 5, panel_y - 25),
            (panel_x + 350, height - 10),
            (25, 25, 25),
            -1
        )

        cv2.putText(
            frame,
            "VIRTUAL SLINGSHOT SIMULATION",
            (panel_x, panel_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2
        )

        cv2.putText(
            frame,
            f"State: {self.state}",
            (panel_x, panel_y + 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 255),
            1
        )

        cv2.putText(
            frame,
            f"Proximity: {self.proximity:.2f}",
            (panel_x, panel_y + 53),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1
        )

        cv2.putText(
            frame,
            f"Compression: {self.compression:.3f} m",
            (panel_x, panel_y + 78),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1
        )

        cv2.putText(
            frame,
            f"Potential Energy: {self.potential_energy:.3f} J",
            (panel_x, panel_y + 103),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            1
        )

        cv2.putText(
            frame,
            f"Simulated Releases: {self.launch_count}",
            (panel_x, panel_y + 128),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1
        )

        cv2.putText(
            frame,
            f"Trigger: {self.trigger_proximity:.2f}",
            (panel_x, panel_y + 153),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (200, 200, 200),
            1
        )

        # Virtual slingshot origin.
        origin_x = width // 2
        origin_y = height - 70

        cv2.circle(
            frame,
            (origin_x, origin_y),
            8,
            (180, 100, 255),
            -1
        )

        # Draw projectile.
        if self.ball_active:
            ball_position = (
                int(self.ball_x),
                int(self.ball_y)
            )

            cv2.circle(
                frame,
                ball_position,
                10,
                (0, 140, 255),
                -1
            )

            cv2.circle(
                frame,
                ball_position,
                13,
                (255, 255, 255),
                2
            )

            cv2.putText(
                frame,
                "SIMULATED PROJECTILE",
                (ball_position[0] + 15, ball_position[1]),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 140, 255),
                1
            )