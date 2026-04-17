from __future__ import annotations

import argparse
import platform
from unittest.mock import MagicMock

import cv2


def open_webcam_capture(camera_index: int) -> cv2.VideoCapture | None:
    backends: list[tuple[int, str]] = []
    if platform.system() == "Windows":
        backends.extend(
            [
                (cv2.CAP_DSHOW, "CAP_DSHOW"),
                (cv2.CAP_ANY, "CAP_ANY"),
                (cv2.CAP_MSMF, "CAP_MSMF"),
            ]
        )
    else:
        backends.append((cv2.CAP_ANY, "CAP_ANY"))

    for backend, backend_name in backends:
        cap = cv2.VideoCapture(camera_index, backend)
        if cap.isOpened():
            print(f"Opened webcam index {camera_index} via {backend_name}")
            return cap
        cap.release()

    return None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a webcam-backed Tello simulation with keyboard controls."
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="OpenCV camera index (default: 0)",
    )
    parser.add_argument(
        "--battery",
        type=int,
        default=85,
        help="Battery percentage shown in HUD (default: 85)",
    )
    parser.add_argument(
        "--step",
        type=int,
        default=20,
        help="Distance argument for move commands in cm (default: 20)",
    )
    return parser.parse_args()


def build_mock_tello(battery: int) -> MagicMock:
    tello = MagicMock(name="TelloMock")
    tello.get_battery.return_value = battery

    # Add visible side effects so terminal output reflects each action.
    tello.takeoff.side_effect = lambda: print("Takeoff!")
    tello.land.side_effect = lambda: print("Land!")
    tello.move_forward.side_effect = lambda dist: print(f"Moving forward {dist}cm")
    tello.move_back.side_effect = lambda dist: print(f"Moving back {dist}cm")
    tello.move_left.side_effect = lambda dist: print(f"Moving left {dist}cm")
    tello.move_right.side_effect = lambda dist: print(f"Moving right {dist}cm")

    tello.connect()
    print("Connected to simulated Tello")
    print(f"Battery: {tello.get_battery()}%")
    return tello


def main() -> None:
    args = parse_args()
    tello = build_mock_tello(args.battery)

    cap = open_webcam_capture(args.camera)
    if cap is None:
        raise RuntimeError(
            f"Could not open webcam index {args.camera}. Try --camera 1 or close other apps using the camera."
        )

    print("Controls: q=quit, t=takeoff, l=land, w/s/a/d=move")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            battery = tello.get_battery()
            cv2.putText(
                frame,
                f"Battery: {battery}%",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2,
            )
            cv2.putText(
                frame,
                "SIMULATED FEED",
                (10, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 0, 255),
                2,
            )
            cv2.putText(
                frame,
                "q quit | t takeoff | l land | w/s/a/d move",
                (10, 110),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
            )

            cv2.imshow("Tello Simulation Feed", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("t"):
                tello.takeoff()
            elif key == ord("l"):
                tello.land()
            elif key == ord("w"):
                tello.move_forward(args.step)
            elif key == ord("s"):
                tello.move_back(args.step)
            elif key == ord("a"):
                tello.move_left(args.step)
            elif key == ord("d"):
                tello.move_right(args.step)
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
