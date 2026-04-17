# Drone Project

## Webcam Simulation (no real Tello required)

This project now includes a local webcam simulator so you can test the drone-view loop and print drone actions to the terminal.

Run it from the project root:

```powershell
python -m app.webcam_sim
```

Optional flags:

```powershell
python -m app.webcam_sim --camera 0 --battery 85 --step 20
```

Keyboard controls in the simulator window:

- `q` quit
- `t` takeoff
- `l` land
- `w` move forward
- `s` move back
- `a` move left
- `d` move right

## Run Full Web App in Mock Mode

To run the existing FastAPI + frontend stack without a real drone:

```powershell
$env:MOCK_DRONE = "1"
python main.py
```

Then open http://localhost:8000.

Commands sent from the UI are logged to the backend console.

By default, `MOCK_DRONE=1` now uses your webcam as the backend drone video feed.

If you have multiple cameras, select one with:

```powershell
$env:MOCK_CAMERA_INDEX = "1"
```

If you want the old synthetic mock frames instead of webcam:

```powershell
$env:MOCK_DRONE_WEBCAM = "0"
```
