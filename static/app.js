import {
    HandLandmarker,
    FilesetResolver,
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.34/vision_bundle.mjs";

// ── MediaPipe hand connections (pairs of landmark indices) ──────────────────
const HAND_CONNECTIONS = [
    [0,1],[1,2],[2,3],[3,4],       // thumb
    [0,5],[5,6],[6,7],[7,8],       // index
    [0,9],[9,10],[10,11],[11,12],  // middle
    [0,13],[13,14],[14,15],[15,16],// ring
    [0,17],[17,18],[18,19],[19,20],// pinky
    [5,9],[9,13],[13,17],          // palm
];

// ── Config ──────────────────────────────────────────────────────────────────
const DEAD_ZONE      = 0.18;   // fraction of radius treated as neutral
const SEND_HZ        = 10;
const SEND_INTERVAL  = 1000 / SEND_HZ;

// Joystick zone centers as fraction of canvas dimensions
const LEFT_JOY       = { cx: 0.25, cy: 0.65 };
const RIGHT_JOY      = { cx: 0.75, cy: 0.65 };
const JOY_RADIUS_FRAC = 0.20;  // fraction of canvas height

// Search config
const SPIN_YAW           = 40;     // yaw value during spin (≈ 40°/s)
const SPIN_DURATION_MS   = 9000;   // 360° / 40°/s = 9 s
const APPROACH_FWD       = 30;     // forward RC value during approach
const APPROACH_STOP_W    = 0.35;   // stop when bbox_width / frame_w exceeds this
const APPROACH_TIMEOUT   = 15000;  // abort approach after 15 s
const FRAME_INTERVAL_MS  = 200;    // 5 fps frame capture for YOLO
const DETECTION_FADE_MS  = 600;    // clear last detection after this ms

// ── DOM ──────────────────────────────────────────────────────────────────────
const video    = document.getElementById("webcam");
const canvas   = document.getElementById("overlay");
const ctx      = canvas.getContext("2d");
const wsIndicator   = document.getElementById("ws-indicator");
const wsLabel       = document.getElementById("ws-label");
const valLR         = document.getElementById("val-lr");
const valFB         = document.getElementById("val-fb");
const valUD         = document.getElementById("val-ud");
const valYaw        = document.getElementById("val-yaw");
const posX          = document.getElementById("pos-x");
const posY          = document.getElementById("pos-y");
const posZ          = document.getElementById("pos-z");
const posHdg        = document.getElementById("pos-hdg");
const searchStatus  = document.getElementById("search-status");
const searchSelect  = document.getElementById("search-target");
const btnSearch     = document.getElementById("btn-search");
const batEl         = document.getElementById("bat");

// ── Control lock ─────────────────────────────────────────────────────────────
let locked = true;   // starts locked until takeoff

function lock() {
    locked = true;
    btnSearch.disabled = true;
    sendJSON({ type: "rc", left_right: 0, forward_backward: 0, up_down: 0, yaw: 0 });
}

function unlock() {
    locked = false;
    btnSearch.disabled = false;
}

// ── Search state ──────────────────────────────────────────────────────────────
// searchPhase: "idle" | "spinning" | "approaching" | "done"
let searchPhase      = "idle";
let searchResult     = null;   // "found" | "not_found" | null
let spinStartTime    = 0;
let approachStartTime = 0;
let lastDetection    = null;   // most recent YOLO result dict or null
let lastDetectionAt  = 0;      // performance.now() of last detection
let searchFrameTimer = null;

// ── Drone video ───────────────────────────────────────────────────────────────
let droneFrame   = null;   // ImageBitmap | null — most recent frame from server
let lastFrameAt  = 0;      // performance.now() when last frame was received
const FRAME_STALE_MS = 2000;

function setSearchStatus(phase, text) {
    searchStatus.className = phase;
    searchStatus.textContent = text;
}

function clearSearchStatus() {
    searchStatus.className = "";
    searchStatus.textContent = "";
}

function stopSearchFrameTimer() {
    if (searchFrameTimer !== null) {
        clearInterval(searchFrameTimer);
        searchFrameTimer = null;
    }
}

function startSearch() {
    const target = searchSelect.value;
    lock();
    searchPhase = "spinning";
    spinStartTime = performance.now();
    lastDetection = null;

    sendJSON({ type: "search_start", target });
    btnSearch.classList.add("active");
    setSearchStatus("spinning", `Searching for "${target}"…`);

    // Capture drone video frames for YOLO detection
    searchFrameTimer = setInterval(() => {
        if (searchPhase === "idle" || searchPhase === "done") return;
        if (!wsConnected || ws.readyState !== WebSocket.OPEN) return;
        if (!droneFrame) return;

        const off = new OffscreenCanvas(320, 240);
        off.getContext("2d").drawImage(droneFrame, 0, 0, 320, 240);
        off.convertToBlob({ type: "image/jpeg", quality: 0.7 })
            .then(b => b.arrayBuffer())
            .then(buf => {
                if (ws.readyState === WebSocket.OPEN) ws.send(buf);
            });
    }, FRAME_INTERVAL_MS);
}

function finishSearch(result) {
    stopSearchFrameTimer();
    sendJSON({ type: "search_stop" });
    sendJSON({ type: "rc", left_right: 0, forward_backward: 0, up_down: 0, yaw: 0 });
    searchPhase  = "done";
    searchResult = result;
    btnSearch.classList.remove("active");

    if (result === "found") {
        setSearchStatus("found", "Found ✓");
    } else {
        setSearchStatus("not-found", "Not Found ✗");
    }

    // Unlock manual controls after showing the result for 2 s
    setTimeout(() => {
        searchPhase  = "idle";
        searchResult = null;
        clearSearchStatus();
        unlock();
    }, 2000);
}

function abortSearch() {
    if (searchPhase === "idle") return;
    stopSearchFrameTimer();
    sendJSON({ type: "search_stop" });
    searchPhase = "idle";
    btnSearch.classList.remove("active");
    clearSearchStatus();
}

function handleDetection(result) {
    if (searchPhase !== "spinning" && searchPhase !== "approaching") return;

    if (result !== null) {
        lastDetection   = result;
        lastDetectionAt = performance.now();
    }

    if (searchPhase === "spinning" && result !== null) {
        // Target found — switch to approach phase
        searchPhase       = "approaching";
        approachStartTime = performance.now();
        setSearchStatus("approaching", `Target acquired — approaching`);
        return;
    }

    if (searchPhase === "approaching" && result !== null) {
        // Check if we're close enough
        const bboxW = result.x2 - result.x1;
        if (bboxW / result.frame_w >= APPROACH_STOP_W) {
            finishSearch("found");
        }
    }
}

/** Compute autonomous RC command for the current search phase. */
function getSearchRC() {
    if (searchPhase === "spinning") {
        return { type: "rc", left_right: 0, forward_backward: 0, up_down: 0, yaw: SPIN_YAW };
    }

    if (searchPhase === "approaching") {
        const det = performance.now() - lastDetectionAt < DETECTION_FADE_MS ? lastDetection : null;
        if (det) {
            // Unmirrored drone frame: center_x > 0.5 → object is camera-right → yaw right
            const centerX = (det.x1 + det.x2) / 2 / det.frame_w;
            const yaw = Math.round((centerX - 0.5) * 80);
            return { type: "rc", left_right: 0, forward_backward: APPROACH_FWD, up_down: 0, yaw };
        }
        // Lost sight momentarily — creep forward
        return { type: "rc", left_right: 0, forward_backward: 15, up_down: 0, yaw: 0 };
    }

    return null;
}

// ── WebSocket ────────────────────────────────────────────────────────────────
let ws = null;
let wsConnected  = false;
let lastSendTime = 0;

function connectWS() {
    const protocol = location.protocol === "https:" ? "wss" : "ws";
    ws = new WebSocket(`${protocol}://${location.host}/ws`);

    ws.onopen = () => {
        wsConnected = true;
        wsIndicator.classList.add("connected");
        wsLabel.textContent = "Connected";
    };
    ws.onclose = () => {
        wsConnected = false;
        wsIndicator.classList.remove("connected");
        wsLabel.textContent = "Disconnected — retrying…";
        setTimeout(connectWS, 2000);
    };
    ws.onerror = () => ws.close();

    ws.onmessage = (event) => {
        if (event.data instanceof Blob) {
            // Binary message = drone video frame from server
            createImageBitmap(event.data).then(bmp => {
                if (droneFrame) droneFrame.close();
                droneFrame = bmp;
                lastFrameAt = performance.now();
            });
            return;
        }
        const msg = JSON.parse(event.data);
        if (msg.type === "position") {
            posX.textContent   = String(msg.x.toFixed(1)).padStart(7);
            posY.textContent   = String(msg.y.toFixed(1)).padStart(7);
            posZ.textContent   = String(msg.z.toFixed(1)).padStart(7);
            posHdg.textContent = String(msg.heading.toFixed(1)).padStart(5);
        } else if (msg.type === "detection") {
            handleDetection(msg.result);
        } else if (msg.type === "drone_status") {
            batEl.textContent = msg.battery !== null && msg.battery !== undefined
                ? msg.battery : "--";
        }
    };
}

function sendJSON(msg) {
    if (wsConnected && ws.readyState === WebSocket.OPEN) {
        ws.send(JSON.stringify(msg));
    }
}

// ── Button handlers ───────────────────────────────────────────────────────────
document.getElementById("btn-takeoff").addEventListener("click", () => {
    unlock();
    sendJSON({ type: "takeoff" });
});
document.getElementById("btn-land").addEventListener("click", () => {
    abortSearch();
    lock();
    sendJSON({ type: "land" });
});
document.getElementById("btn-rtb").addEventListener("click", () => {
    abortSearch();
    lock();
    sendJSON({ type: "return_to_base" });
});
document.getElementById("btn-emergency").addEventListener("click", () => {
    abortSearch();
    lock();
    sendJSON({ type: "emergency" });
});
btnSearch.addEventListener("click", () => {
    if (searchPhase !== "idle") {
        abortSearch();
        unlock();
    } else {
        startSearch();
    }
});

// Escape key = emergency
document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
        abortSearch();
        lock();
        sendJSON({ type: "emergency" });
    }
});

// ── MediaPipe ────────────────────────────────────────────────────────────────
async function initMediaPipe() {
    const vision = await FilesetResolver.forVisionTasks(
        "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.34/wasm"
    );
    return HandLandmarker.createFromOptions(vision, {
        baseOptions: {
            modelAssetPath:
                "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task",
            delegate: "GPU",
        },
        runningMode: "VIDEO",
        numHands: 2,
    });
}

function resizeCanvas() {
    canvas.width  = window.innerWidth;
    canvas.height = window.innerHeight;
}

async function initCamera() {
    const stream = await navigator.mediaDevices.getUserMedia({ video: true });
    video.srcObject = stream;
    await new Promise((res) => { video.onloadedmetadata = res; });
    await video.play();
}

// ── Joystick maths ───────────────────────────────────────────────────────────
function landmarkToJoystick(wrist, zone, radius) {
    const px = (1 - wrist.x) * canvas.width;   // mirror X
    const py = wrist.y * canvas.height;
    const cx = zone.cx * canvas.width;
    const cy = zone.cy * canvas.height;
    const dx = (px - cx) / radius;
    const dy = (py - cy) / radius;
    const dist = Math.hypot(dx, dy);

    if (dist < DEAD_ZONE) return { x: 0, y: 0 };

    const scale = Math.min((dist - DEAD_ZONE) / (1 - DEAD_ZONE), 1.0);
    return {
        x: Math.round((dx / dist) * scale * 100),
        y: Math.round((dy / dist) * scale * 100),
    };
}

function parseHands(result) {
    let left = null, right = null;
    if (!result.landmarks) return { left, right };
    for (let i = 0; i < result.landmarks.length; i++) {
        const label = result.handedness[i][0].categoryName;
        if (label === "Left")  left  = result.landmarks[i];
        else                   right = result.landmarks[i];
    }
    return { left, right };
}

// ── Rendering ────────────────────────────────────────────────────────────────
function drawDroneFrame() {
    const cw = canvas.width, ch = canvas.height;

    // Expire stale frame
    if (droneFrame && performance.now() - lastFrameAt > FRAME_STALE_MS) {
        droneFrame.close();
        droneFrame = null;
    }

    if (!droneFrame) {
        // Fallback: draw browser webcam directly when server isn't sending frames
        if (video.readyState >= 2) {
            ctx.save();
            ctx.translate(cw, 0);
            ctx.scale(-1, 1);  // mirror to match hand-skeleton display
            ctx.drawImage(video, 0, 0, cw, ch);
            ctx.restore();
            ctx.fillStyle = "rgba(0,0,0,0.45)";
            ctx.fillRect(0, 0, 190, 26);
            ctx.fillStyle = "rgba(255,80,80,0.95)";
            ctx.font = "bold 13px monospace";
            ctx.textAlign = "left";
            ctx.textBaseline = "middle";
            ctx.fillText("SIMULATED FEED", 8, 13);
        } else {
            ctx.fillStyle = "#0a0a2e";
            ctx.fillRect(0, 0, cw, ch);
            ctx.fillStyle = "#ffffff";
            ctx.font = "bold 28px monospace";
            ctx.textAlign = "center";
            ctx.textBaseline = "middle";
            ctx.fillText("NO DRONE FEED", cw / 2, ch / 2);
            ctx.font = "16px monospace";
            ctx.fillStyle = "rgba(255,255,255,0.6)";
            ctx.fillText("Waiting for camera…", cw / 2, ch / 2 + 40);
        }
        return;
    }

    const scale = Math.max(cw / droneFrame.width, ch / droneFrame.height);
    const sw = droneFrame.width * scale, sh = droneFrame.height * scale;
    const dx = (cw - sw) / 2, dy = (ch - sh) / 2;

    // Drone camera faces forward — display unmirrored
    ctx.drawImage(droneFrame, dx, dy, sw, sh);
}

function drawJoystickCircle(zone, radius, stickPx, isLocked) {
    const cx = zone.cx * canvas.width;
    const cy = zone.cy * canvas.height;

    const ringColor  = isLocked ? "rgba(180,40,40,0.5)"  : "rgba(255,255,255,0.5)";
    const fillColor  = isLocked ? "rgba(180,40,40,0.08)" : "rgba(255,255,255,0.06)";
    const innerColor = isLocked ? "rgba(180,40,40,0.25)" : "rgba(255,255,255,0.25)";
    const crossColor = isLocked ? "rgba(180,40,40,0.3)"  : "rgba(255,255,255,0.3)";

    ctx.beginPath();
    ctx.arc(cx, cy, radius, 0, Math.PI * 2);
    ctx.strokeStyle = ringColor; ctx.lineWidth = 2; ctx.stroke();
    ctx.fillStyle = fillColor; ctx.fill();

    ctx.beginPath();
    ctx.arc(cx, cy, radius * DEAD_ZONE, 0, Math.PI * 2);
    ctx.strokeStyle = innerColor; ctx.lineWidth = 1; ctx.stroke();

    ctx.strokeStyle = crossColor; ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(cx - radius, cy); ctx.lineTo(cx + radius, cy);
    ctx.moveTo(cx, cy - radius); ctx.lineTo(cx, cy + radius);
    ctx.stroke();

    if (!isLocked && stickPx) {
        const dx = stickPx.x - cx, dy = stickPx.y - cy;
        const dist = Math.hypot(dx, dy);
        const clampedX = dist > radius ? cx + (dx / dist) * radius : stickPx.x;
        const clampedY = dist > radius ? cy + (dy / dist) * radius : stickPx.y;

        ctx.beginPath();
        ctx.arc(clampedX, clampedY, 14, 0, Math.PI * 2);
        ctx.fillStyle = "rgba(46,204,113,0.85)"; ctx.fill();
        ctx.strokeStyle = "#fff"; ctx.lineWidth = 2; ctx.stroke();

        ctx.beginPath();
        ctx.moveTo(cx, cy); ctx.lineTo(clampedX, clampedY);
        ctx.strokeStyle = "rgba(46,204,113,0.5)"; ctx.lineWidth = 2; ctx.stroke();
    }

    if (isLocked) {
        ctx.fillStyle = "rgba(220,60,60,0.8)";
        ctx.font = `bold ${Math.round(radius * 0.28)}px monospace`;
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText("LOCKED", cx, cy);
    }
}

function drawHandSkeleton(landmarks) {
    if (!landmarks) return;
    ctx.strokeStyle = "rgba(255,255,255,0.6)"; ctx.lineWidth = 2;
    for (const [a, b] of HAND_CONNECTIONS) {
        const lA = landmarks[a], lB = landmarks[b];
        ctx.beginPath();
        ctx.moveTo((1 - lA.x) * canvas.width, lA.y * canvas.height);
        ctx.lineTo((1 - lB.x) * canvas.width, lB.y * canvas.height);
        ctx.stroke();
    }
    for (const lm of landmarks) {
        ctx.beginPath();
        ctx.arc((1 - lm.x) * canvas.width, lm.y * canvas.height, 4, 0, Math.PI * 2);
        ctx.fillStyle = "rgba(255,255,255,0.8)"; ctx.fill();
    }
}

function wristPixel(landmarks) {
    if (!landmarks) return null;
    const w = landmarks[0];
    return { x: (1 - w.x) * canvas.width, y: w.y * canvas.height };
}

function drawSpinProgress() {
    const elapsed = performance.now() - spinStartTime;
    const frac = Math.min(elapsed / SPIN_DURATION_MS, 1);
    const cx = canvas.width / 2, cy = 56, r = 22;

    // Track ring
    ctx.beginPath();
    ctx.arc(cx, cy, r, 0, Math.PI * 2);
    ctx.strokeStyle = "rgba(155,89,182,0.25)";
    ctx.lineWidth = 4;
    ctx.stroke();

    // Progress arc
    ctx.beginPath();
    ctx.arc(cx, cy, r, -Math.PI / 2, -Math.PI / 2 + frac * Math.PI * 2);
    ctx.strokeStyle = "rgba(155,89,182,0.9)";
    ctx.lineWidth = 4;
    ctx.stroke();
}

function drawResultOverlay() {
    if (searchPhase !== "done" || !searchResult) return;
    const text  = searchResult === "found" ? "FOUND ✓" : "NOT FOUND ✗";
    const color = searchResult === "found" ? "rgba(46,204,113,0.92)" : "rgba(231,76,60,0.92)";
    ctx.save();
    ctx.font = `bold ${Math.round(canvas.height * 0.1)}px monospace`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    // Shadow for legibility
    ctx.shadowColor = "rgba(0,0,0,0.7)";
    ctx.shadowBlur = 20;
    ctx.fillStyle = color;
    ctx.fillText(text, canvas.width / 2, canvas.height / 2);
    ctx.restore();
}

function drawDetectionOverlay() {
    const det = lastDetection;
    if (!det) return;
    if (searchPhase !== "spinning" && searchPhase !== "approaching") return;
    if (performance.now() - lastDetectionAt > DETECTION_FADE_MS) return;

    const cw = canvas.width, ch = canvas.height;

    // Scale from capture resolution (320×240) to canvas (drone frame is unmirrored)
    const scaleX = cw / det.frame_w;
    const scaleY = ch / det.frame_h;

    const dispX1 = det.x1 * scaleX;
    const dispX2 = det.x2 * scaleX;
    const dispY1 = det.y1 * scaleY;
    const dispY2 = det.y2 * scaleY;
    const bw = dispX2 - dispX1;
    const bh = dispY2 - dispY1;

    // Bounding box
    ctx.strokeStyle = "#00ff88";
    ctx.lineWidth = 3;
    ctx.strokeRect(dispX1, dispY1, bw, bh);

    // Label badge
    const label = `${det.label}  ${Math.round(det.conf * 100)}%`;
    ctx.font = "bold 14px monospace";
    const tw = ctx.measureText(label).width + 10;
    ctx.fillStyle = "rgba(0,255,136,0.88)";
    ctx.fillRect(dispX1, dispY1 - 22, tw, 22);
    ctx.fillStyle = "#000";
    ctx.textBaseline = "middle";
    ctx.fillText(label, dispX1 + 5, dispY1 - 11);
}

// ── Main loop ────────────────────────────────────────────────────────────────
async function main() {
    connectWS();

    let landmarker = null;
    let lastVideoTime = -1;
    let lastHands = { left: null, right: null };

    function loop(timestamp) {
        requestAnimationFrame(loop);

        // Run MediaPipe only when ready and webcam has a new frame
        if (landmarker && video.currentTime !== lastVideoTime) {
            lastVideoTime = video.currentTime;
            const result = landmarker.detectForVideo(video, timestamp);
            lastHands = parseHands(result);
        }
        const { left, right } = lastHands;

        // Manual joystick values (only relevant when unlocked + idle search)
        const radius = JOY_RADIUS_FRAC * canvas.height;
        const leftJoy  = left  ? landmarkToJoystick(left[0],  LEFT_JOY,  radius) : { x: 0, y: 0 };
        const rightJoy = right ? landmarkToJoystick(right[0], RIGHT_JOY, radius) : { x: 0, y: 0 };
        const manualCmd = {
            type: "rc",
            yaw:              leftJoy.x,
            up_down:         -leftJoy.y,
            left_right:       rightJoy.x,
            forward_backward: -rightJoy.y,
        };

        // ── Search timeout checks ──────────────────────────────────────────
        const now = performance.now();
        if (searchPhase === "spinning" && now - spinStartTime >= SPIN_DURATION_MS) {
            finishSearch("not_found");
        }
        if (searchPhase === "approaching" && now - approachStartTime >= APPROACH_TIMEOUT) {
            finishSearch("not_found");
        }

        // ── Draw ──────────────────────────────────────────────────────────
        drawDroneFrame();
        drawJoystickCircle(LEFT_JOY,  radius, left  ? wristPixel(left)  : null, locked);
        drawJoystickCircle(RIGHT_JOY, radius, right ? wristPixel(right) : null, locked);

        if (!locked && searchPhase === "idle") {
            drawHandSkeleton(left);
            drawHandSkeleton(right);
        }

        if (searchPhase === "spinning") drawSpinProgress();
        drawDetectionOverlay();
        drawResultOverlay();

        // ── HUD ────────────────────────────────────────────────────────────
        const displayCmd = locked ? { left_right: 0, forward_backward: 0, up_down: 0, yaw: 0 } : manualCmd;
        valLR.textContent  = String(displayCmd.left_right).padStart(4);
        valFB.textContent  = String(displayCmd.forward_backward).padStart(4);
        valUD.textContent  = String(displayCmd.up_down).padStart(4);
        valYaw.textContent = String(displayCmd.yaw).padStart(4);

        // ── RC send ────────────────────────────────────────────────────────
        if (now - lastSendTime >= SEND_INTERVAL) {
            lastSendTime = now;

            const searchRC = getSearchRC();
            if (searchRC) {
                sendJSON(searchRC);
            } else if (!locked) {
                sendJSON(manualCmd);
            }
        }
    }

    // Size canvas on first animation frame (guarantees layout is complete)
    requestAnimationFrame((ts) => {
        resizeCanvas();
        window.addEventListener("resize", resizeCanvas);
        loop(ts);
    });

    // Init camera + MediaPipe in background — hand control is a progressive enhancement
    try {
        const [lm] = await Promise.all([initMediaPipe(), initCamera()]);
        landmarker = lm;
    } catch (err) {
        console.warn("MediaPipe / camera init failed — hand control unavailable:", err);
    }
}

main().catch(console.error);
