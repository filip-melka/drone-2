from __future__ import annotations

import logging
import os
import threading
import time
from abc import ABC, abstractmethod

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# Matches Tello native resolution (H, W, C)
_BLANK_SHAPE = (720, 960, 3)


class DroneInterface(ABC):
    @abstractmethod
    def connect(self) -> None: ...

    @abstractmethod
    def takeoff(self) -> None: ...

    @abstractmethod
    def land(self) -> None: ...

    @abstractmethod
    def emergency(self) -> None: ...

    @abstractmethod
    def send_rc_control(
        self,
        left_right: int,
        forward_backward: int,
        up_down: int,
        yaw: int,
    ) -> None: ...

    @abstractmethod
    def start_video(self) -> None: ...

    @abstractmethod
    def stop_video(self) -> None: ...

    @abstractmethod
    def get_frame(self) -> np.ndarray | None:
        """Return the most recent BGR frame, or None if unavailable."""
        ...

    @abstractmethod
    def is_connected(self) -> bool: ...

    def get_battery(self) -> int | None:
        """Return battery percentage (0–100), or None if unavailable."""
        return None


class TelloDrone(DroneInterface):
    def __init__(self) -> None:
        # Lazy import so MockDrone works without djitellopy installed
        from djitellopy import Tello  # noqa: PLC0415
        self._tello = Tello()
        self._connected = False
        self._frame_reader = None
        self._keepalive_thread: threading.Thread | None = None

    def connect(self) -> None:
        self._tello.connect()
        self._connected = True
        logger.info("Tello connected — battery=%d%%", self._tello.get_battery())

    def takeoff(self) -> None:
        self._tello.takeoff()

    def land(self) -> None:
        self._tello.land()

    def emergency(self) -> None:
        self._tello.emergency()

    def send_rc_control(
        self,
        left_right: int,
        forward_backward: int,
        up_down: int,
        yaw: int,
    ) -> None:
        self._tello.send_rc_control(left_right, forward_backward, up_down, yaw)

    def start_video(self) -> None:
        self._tello.streamon()
        self._frame_reader = self._tello.get_frame_read()
        self._keepalive_thread = threading.Thread(
            target=self._keepalive_loop, daemon=True
        )
        self._keepalive_thread.start()

    def stop_video(self) -> None:
        self._connected = False  # signals keepalive thread to stop
        self._tello.streamoff()
        self._frame_reader = None

    def get_frame(self) -> np.ndarray | None:
        if self._frame_reader is None:
            return None
        frame = self._frame_reader.frame
        if frame is None or frame.size == 0:
            return None
        return frame.copy()

    def get_battery(self) -> int | None:
        try:
            return self._tello.get_battery()
        except Exception:
            return None

    def is_connected(self) -> bool:
        if not self._connected:
            return False
        try:
            self._tello.get_battery()
            return True
        except Exception:
            self._connected = False
            return False

    def _keepalive_loop(self) -> None:
        while self._connected:
            time.sleep(10)
            if self._connected:
                try:
                    self._tello.send_keepalive()
                except Exception as exc:
                    logger.warning("Keepalive failed: %s", exc)


class MockDrone(DroneInterface):
    """Generates a test frame (black + timestamp) at ~30 fps in a daemon thread."""

    def __init__(self) -> None:
        self._frame: np.ndarray = np.zeros(_BLANK_SHAPE, dtype=np.uint8)
        self._running = False
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()

    def connect(self) -> None:
        logger.info("MockDrone: simulated connect")

    def takeoff(self) -> None:
        logger.info("MockDrone: takeoff")

    def land(self) -> None:
        logger.info("MockDrone: land")

    def emergency(self) -> None:
        logger.info("MockDrone: emergency")

    def send_rc_control(
        self,
        left_right: int,
        forward_backward: int,
        up_down: int,
        yaw: int,
    ) -> None:
        pass

    def start_video(self) -> None:
        self._running = True
        self._thread = threading.Thread(target=self._generate_frames, daemon=True)
        self._thread.start()

    def stop_video(self) -> None:
        self._running = False

    def get_frame(self) -> np.ndarray | None:
        with self._lock:
            return self._frame.copy()

    def is_connected(self) -> bool:
        return True

    def _generate_frames(self) -> None:
        while self._running:
            frame = np.zeros(_BLANK_SHAPE, dtype=np.uint8)
            ts = time.strftime("%H:%M:%S")
            cv2.putText(frame, f"MOCK DRONE  {ts}", (30, 90),
                        cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 220, 80), 3)
            cv2.putText(frame, "No real drone connected", (30, 160),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (120, 120, 120), 2)
            with self._lock:
                self._frame = frame
            time.sleep(1 / 30)


def create_drone() -> DroneInterface:
    """
    Returns a connected DroneInterface with video started.
    Falls back to MockDrone if MOCK_DRONE=1 or if Tello connection fails.
    """
    if os.environ.get("MOCK_DRONE") == "1":
        logger.info("MOCK_DRONE=1 — using MockDrone")
        drone: DroneInterface = MockDrone()
        drone.connect()
        drone.start_video()
        return drone

    try:
        drone = TelloDrone()
        drone.connect()
        drone.start_video()
        logger.info("TelloDrone started successfully")
        return drone
    except Exception as exc:
        logger.warning("TelloDrone failed (%s) — falling back to MockDrone", exc)
        fallback: DroneInterface = MockDrone()
        fallback.connect()
        fallback.start_video()
        return fallback
