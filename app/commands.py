from __future__ import annotations

from .drone import DroneInterface
from .tracker import DroneTracker


def handle_message(
    msg: dict,
    tracker: DroneTracker,
    drone: DroneInterface | None = None,
) -> dict | None:
    """
    Process an incoming WebSocket message.
    Returns an optional dict to send back to the client.
    """
    t = msg.get("type")

    if t == "rc":
        tracker.update(
            msg["left_right"],
            msg["forward_backward"],
            msg["up_down"],
            msg["yaw"],
        )
        if drone is not None:
            try:
                drone.send_rc_control(
                    msg["left_right"],
                    msg["forward_backward"],
                    msg["up_down"],
                    msg["yaw"],
                )
            except Exception as exc:
                print(f"[RC] send_rc_control failed: {exc}")
        pos = tracker.position_dict()
        print(
            f"[RC]  lr={msg['left_right']:4}  fb={msg['forward_backward']:4}"
            f"  ud={msg['up_down']:4}  yaw={msg['yaw']:4}"
            f"  |  x={pos['x']:7.1f}cm  y={pos['y']:7.1f}cm"
            f"  z={pos['z']:7.1f}cm  hdg={pos['heading']:6.1f}°"
        )
        return pos

    elif t == "takeoff":
        print("[CMD] takeoff")
        if drone is not None:
            try:
                drone.takeoff()
            except Exception as exc:
                print(f"[CMD] takeoff failed: {exc}")

    elif t == "land":
        print("[CMD] land")
        if drone is not None:
            try:
                drone.land()
            except Exception as exc:
                print(f"[CMD] land failed: {exc}")
        tracker.reset()

    elif t == "emergency":
        print("[EMERGENCY] motors cut — drone stopped immediately")
        if drone is not None:
            try:
                drone.emergency()
            except Exception as exc:
                print(f"[EMERGENCY] failed: {exc}")
        tracker.reset()

    elif t == "return_to_base":
        _handle_return_to_base(tracker, drone)

    elif t == "search_start":
        print(f"[SEARCH] target: {msg.get('target')}")

    elif t == "search_stop":
        print("[SEARCH] stopped")

    else:
        print(f"[???] unknown message: {msg}")

    return None


def _handle_return_to_base(tracker: DroneTracker, drone: DroneInterface | None) -> None:
    dist_h = tracker.horizontal_distance
    yaw_c  = tracker.yaw_correction

    print("[RTB] ── Return to Base initiated ──────────────────────────")
    print(
        f"[RTB] Current position:  x={tracker.x:7.1f}cm  y={tracker.y:7.1f}cm"
        f"  z={tracker.z:7.1f}cm  hdg={tracker.heading:6.1f}°"
    )

    if dist_h < 5 and abs(tracker.z) < 5:
        print("[RTB] Already at origin — landing")
        print("[CMD] land")
        if drone is not None:
            try:
                drone.land()
            except Exception as exc:
                print(f"[CMD] land failed: {exc}")
        tracker.reset()
        return

    # Step 1 – stop current movement
    print("[RTB] Step 1: stop  →  rc(0, 0, 0, 0)")
    if drone is not None:
        try:
            drone.send_rc_control(0, 0, 0, 0)
        except Exception as exc:
            print(f"[RTB] send_rc_control failed: {exc}")

    # Step 2 – yaw to face origin (skip if already pointing there)
    if abs(yaw_c) > 5:
        direction = "right" if yaw_c > 0 else "left"
        print(f"[RTB] Step 2: yaw {direction} {abs(yaw_c):.0f}° to face origin"
              f"  →  rc(0, 0, 0, {int(yaw_c):+d})")
    else:
        print("[RTB] Step 2: already facing origin — skip yaw")

    # Step 3 – fly horizontally to origin
    if dist_h > 5:
        print(f"[RTB] Step 3: fly {dist_h:.0f}cm to origin  →  rc(0, +speed, 0, 0)")

    # Step 4 – adjust altitude back to 0
    if abs(tracker.z) > 5:
        direction = "descend" if tracker.z > 0 else "ascend"
        print(f"[RTB] Step 4: {direction} {abs(tracker.z):.0f}cm  →  rc(0, 0, {int(-tracker.z):+d}, 0)")

    # Step 5 – land
    print("[RTB] Step 5: land")
    print("[CMD] land")
    print("[RTB] ────────────────────────────────────────────────────────")

    tracker.reset()
