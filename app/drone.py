from __future__ import annotations

import logging
import os
import platform
import threading
import time
from abc import ABC, abstractmethod

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# Matches Tello native resolution (H, W, C)
_BLANK_SHAPE = (720, 960, 3)


def _open_webcam_capture(camera_index: int) -> cv2.VideoCapture | None:
    """Open webcam with a backend order that is more stable on Windows."""
    backend_candidates: list[tuple[int, str]] = []
    if platform.system() == "Windows":
        # DirectShow is often more reliable than MSMF for USB webcams.
        backend_candidates.extend(
            [
                (cv2.CAP_DSHOW, "CAP_DSHOW"),
                (cv2.CAP_ANY, "CAP_ANY"),
                (cv2.CAP_MSMF, "CAP_MSMF"),
            ]
        )
    else:
        backend_candidates.append((cv2.CAP_ANY, "CAP_ANY"))

    for backend, backend_name in backend_candidates:
        cap = cv2.VideoCapture(camera_index, backend)
        if cap.isOpened():
            logger.info(
                "WebcamMockDrone: opened camera %d via %s", camera_index, backend_name
            )
            return cap
        cap.release()

    return None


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


class WebcamMockDrone(DroneInterface):
    """Streams frames from a local webcam as a mock drone video source."""

    def __init__(self, camera_index: int = 0) -> None:
        self._camera_index = camera_index
        self._capture: cv2.VideoCapture | None = None
        self._frame: np.ndarray | None = None  # None until first real webcam frame
        self._running = False
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._failed_reads = 0

    def connect(self) -> None:
        logger.info("WebcamMockDrone: simulated connect (camera=%d)", self._camera_index)

    def takeoff(self) -> None:
        logger.info("WebcamMockDrone: takeoff")

    def land(self) -> None:
        logger.info("WebcamMockDrone: land")

    def emergency(self) -> None:
        logger.info("WebcamMockDrone: emergency")

    def send_rc_control(
        self,
        left_right: int,
        forward_backward: int,
        up_down: int,
        yaw: int,
    ) -> None:
        # No-op for simulation mode.
        return

    def start_video(self) -> None:
        self._capture = _open_webcam_capture(self._camera_index)
        if self._capture is None:
            raise RuntimeError(
                f"Could not open webcam index {self._camera_index}. "
                "Set MOCK_CAMERA_INDEX to another index (e.g. 1)."
            )

        self._running = True
        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()
        logger.info("WebcamMockDrone: video started")

    def stop_video(self) -> None:
        self._running = False
        if self._capture is not None:
            self._capture.release()
            self._capture = None

    def get_frame(self) -> np.ndarray | None:
        with self._lock:
            return self._frame.copy() if self._frame is not None else None

    def is_connected(self) -> bool:
        return self._running

    def get_battery(self) -> int | None:
        return 85

    def _capture_loop(self) -> None:
        while self._running and self._capture is not None:
            ok, frame = self._capture.read()
            if not ok or frame is None:
                self._failed_reads += 1
                # Recover from flaky MSMF/driver states by reopening after repeated failures.
                if self._failed_reads >= 15:
                    logger.warning(
                        "WebcamMockDrone: frame read failed repeatedly; reopening camera"
                    )
                    self._capture.release()
                    self._capture = _open_webcam_capture(self._camera_index)
                    self._failed_reads = 0
                    if self._capture is None:
                        time.sleep(0.5)
                time.sleep(0.02)
                continue

            self._failed_reads = 0

            cv2.putText(
                frame,
                "SIMULATED FEED",
                (10, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 0, 255),
                2,
            )
            cv2.putText(
                frame,
                "DRONE webcam mode",
                (10, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
            )

            with self._lock:
                self._frame = frame

            time.sleep(1 / 30)


def create_drone() -> DroneInterface:
    """
    Returns a connected DroneInterface with video started.
    Falls back to MockDrone if MOCK_DRONE=1 or if Tello connection fails.
    """
    if os.environ.get("MOCK_DRONE") == "1":
        camera_index = int(os.environ.get("MOCK_CAMERA_INDEX", "0"))
        use_webcam = os.environ.get("MOCK_DRONE_WEBCAM", "1") == "1"

        if use_webcam:
            try:
                logger.info(
                    "MOCK_DRONE=1 — using WebcamMockDrone (camera=%d)", camera_index
                )
                webcam_drone: DroneInterface = WebcamMockDrone(camera_index)
                webcam_drone.connect()
                webcam_drone.start_video()
                return webcam_drone
            except Exception as exc:
                logger.warning("WebcamMockDrone failed (%s) — falling back to MockDrone", exc)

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
