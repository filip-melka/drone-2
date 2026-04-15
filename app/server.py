import asyncio
import json
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager

import cv2
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles

from .commands import handle_message
from .detector import detector
from .drone import DroneInterface, create_drone
from .tracker import DroneTracker

# Single-worker executor — serialises YOLO inference, avoids GPU contention
_executor = ThreadPoolExecutor(max_workers=1)
# Separate executor for video frame encoding (keeps YOLO serialisation intact)
_video_executor = ThreadPoolExecutor(max_workers=1)

drone: DroneInterface | None = None
connected_clients: set[WebSocket] = set()

TARGET_FPS = 15


@asynccontextmanager
async def lifespan(app: FastAPI):
    global drone
    drone = create_drone()
    asyncio.create_task(_broadcast_video())
    asyncio.create_task(_broadcast_battery())
    yield
    if drone is not None:
        drone.stop_video()


app = FastAPI(lifespan=lifespan)


async def _broadcast_video() -> None:
    """Background task: grab drone frames, encode as JPEG, broadcast to all clients."""
    loop = asyncio.get_event_loop()
    interval = 1.0 / TARGET_FPS

    while True:
        t_start = loop.time()

        if connected_clients and drone is not None:
            frame_bgr = await loop.run_in_executor(_video_executor, drone.get_frame)

            if frame_bgr is not None:
                ok, buf = cv2.imencode(".jpg", frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, 75])
                if ok:
                    jpeg_bytes = buf.tobytes()
                    for ws in list(connected_clients):
                        try:
                            await ws.send_bytes(jpeg_bytes)
                        except Exception:
                            connected_clients.discard(ws)

        elapsed = loop.time() - t_start
        await asyncio.sleep(max(0.0, interval - elapsed))


async def _broadcast_battery() -> None:
    """Background task: push battery level to all clients every 30 s."""
    while True:
        await asyncio.sleep(30)
        if connected_clients and drone is not None:
            battery = drone.get_battery()
            msg = json.dumps({"type": "drone_status", "battery": battery})
            for ws in list(connected_clients):
                try:
                    await ws.send_text(msg)
                except Exception:
                    connected_clients.discard(ws)


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket) -> None:
    tracker = DroneTracker()
    search_target: str | None = None

    await ws.accept()
    connected_clients.add(ws)
    loop = asyncio.get_event_loop()

    # Send initial drone status (battery) on connect
    if drone is not None:
        battery = drone.get_battery()
        await ws.send_text(json.dumps({"type": "drone_status", "battery": battery}))

    try:
        while True:
            data = await ws.receive()

            # ── Binary frame → YOLO inference ────────────────────────────────
            if data.get("bytes"):
                if search_target is not None:
                    result = await loop.run_in_executor(
                        _executor,
                        detector.detect,
                        data["bytes"],
                        search_target,
                    )
                    await ws.send_text(json.dumps({"type": "detection", "result": result}))
                # Binary frames silently dropped when no search is active

            # ── Text message → command handling ───────────────────────────────
            elif data.get("text"):
                msg = json.loads(data["text"])

                # Intercept search lifecycle messages to update local state
                if msg.get("type") == "search_start":
                    search_target = msg.get("target")
                elif msg.get("type") in ("search_stop", "land", "emergency"):
                    search_target = None

                response = handle_message(msg, tracker, drone)
                if response is not None:
                    await ws.send_text(json.dumps(response))

    except WebSocketDisconnect:
        pass
    finally:
        connected_clients.discard(ws)


app.mount("/", StaticFiles(directory="static", html=True), name="static")
