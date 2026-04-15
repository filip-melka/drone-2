import math
import time

# Approximate Tello maximums
MAX_SPEED_CM_S = 100.0   # cm/s at rc value 100
MAX_YAW_DEG_S  = 100.0   # deg/s at rc value 100


class DroneTracker:
    """
    Dead-reckoning position tracker.

    Coordinate system (world frame, origin = takeoff point):
      X = rightward from initial facing direction
      Y = forward  (initial facing direction)
      Z = altitude (up)

    Heading = degrees clockwise from initial facing (0 = forward, 90 = right).
    """

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.x = 0.0
        self.y = 0.0
        self.z = 0.0
        self.heading = 0.0          # degrees
        self._last_t: float | None = None

    def update(self, lr: int, fb: int, ud: int, yaw: int) -> None:
        """Integrate one RC command into the estimated position."""
        now = time.monotonic()
        if self._last_t is not None:
            dt = now - self._last_t

            # Update heading before translating (rotate-then-translate)
            self.heading = (self.heading + yaw / 100 * MAX_YAW_DEG_S * dt) % 360

            rad  = math.radians(self.heading)
            v_fb = fb / 100 * MAX_SPEED_CM_S
            v_lr = lr / 100 * MAX_SPEED_CM_S

            # Rotate drone-frame velocity into world frame
            self.x += (v_fb * math.sin(rad) + v_lr * math.cos(rad)) * dt
            self.y += (v_fb * math.cos(rad) - v_lr * math.sin(rad)) * dt
            self.z += ud / 100 * MAX_SPEED_CM_S * dt

        self._last_t = now

    # ── Return-to-base helpers ───────────────────────────────────────────────

    @property
    def horizontal_distance(self) -> float:
        return math.hypot(self.x, self.y)

    @property
    def bearing_to_origin(self) -> float:
        """World-frame bearing (degrees) the drone must face to fly toward (0,0)."""
        return math.degrees(math.atan2(-self.x, -self.y)) % 360

    @property
    def yaw_correction(self) -> float:
        """Signed yaw delta (degrees) needed to face the origin. Range: -180..180."""
        delta = (self.bearing_to_origin - self.heading + 180) % 360 - 180
        return round(delta, 1)

    def position_dict(self) -> dict:
        return {
            "type": "position",
            "x":       round(self.x, 1),
            "y":       round(self.y, 1),
            "z":       round(self.z, 1),
            "heading": round(self.heading, 1),
        }
