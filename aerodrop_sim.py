# aerodrop_sim.py

from __future__ import annotations

import os
import sqlite3
import tempfile
import time
from pathlib import Path
from threading import Thread
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler

import cv2
import numpy as np
import onnxruntime as ort
import pandas as pd
import streamlit as st


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent

MODEL_PATH = ROOT / "best.onnx"
MARKER_PATH = ROOT / "marker.png"
DB_PATH = ROOT / "aerodrop_blackbox.db"

WIDTH = 640
HEIGHT = 480
INPUT_SIZE = 640

CONFIDENCE = 0.50
NMS_THRESHOLD = 0.45

LOCK_RADIUS = 60
LOCK_FRAMES = 5

TICKS = 42

ORIGIN = (13.0977, 77.5915)
DESTINATION = (13.1682, 77.5354)

st.set_page_config(
    page_title="AeroDrop | Ground Control",
    page_icon="A",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# HOMEPAGE SERVER
# ============================================================

@st.cache_resource
def start_home_server():

    class QuietHandler(SimpleHTTPRequestHandler):

        def log_message(self, format, *args):
            pass

    handler = lambda *args, **kwargs: QuietHandler(
        *args,
        directory=str(ROOT),
        **kwargs
    )

    try:
        server = ThreadingHTTPServer(
            ("127.0.0.1", 8000),
            handler
        )

        thread = Thread(
            target=server.serve_forever,
            daemon=True
        )

        thread.start()

        return server

    except OSError:
        return None


HOME_SERVER = start_home_server()


# ============================================================
# DARK AEROSPACE THEME
# ============================================================

st.markdown("""
<style>

/* COLORS */

:root {
    --bg: #070B12;
    --sidebar: #0A111D;
    --panel: #0C1523;
    --panel-hover: #101E30;
    --border: #1E3045;
    --blue: #38BDF8;
    --blue-dark: #0284C7;
    --text: #E8EEF7;
    --muted: #94A3B8;
    --green: #22C55E;
    --amber: #F59E0B;
    --red: #EF4444;
}

/* GLOBAL */

.stApp,
[data-testid="stAppViewContainer"] {
    background: var(--bg) !important;
    color: var(--text) !important;
}

[data-testid="stHeader"] {
    background: var(--bg) !important;
}

[data-testid="stToolbar"],
[data-testid="stDecoration"] {
    visibility: hidden;
}

#MainMenu,
footer {
    visibility: hidden;
}

.block-container {
    max-width: 1500px;
    padding: 1.8rem 2.5rem 3rem;
}

/* SIDEBAR */

[data-testid="stSidebar"] {
    background: var(--sidebar) !important;
    border-right: 1px solid var(--border);
}

[data-testid="stSidebar"] > div:first-child {
    background: var(--sidebar) !important;
}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label {
    color: var(--text) !important;
}

/* BRAND */

.brand-title {
    color: #F1F5F9 !important;
    font-family: Inter, sans-serif;
    font-size: 25px;
    font-weight: 900;
    letter-spacing: 5px;
    line-height: 1.5;
    padding: 3px 2px 5px;
    white-space: nowrap;
}

.brand-subtitle {
    color: var(--blue) !important;
    font-family: monospace;
    font-size: 10px;
    letter-spacing: 2px;
    line-height: 1.6;
}

/* HEADINGS */

h1, h2, h3, h4 {
    color: var(--text) !important;
}

p, label {
    color: var(--text);
}

small {
    color: var(--muted);
}

/* TABS */

button[data-baseweb="tab"] {
    color: var(--muted) !important;
    font-family: monospace;
    font-size: 12px;
    letter-spacing: 1px;
}

button[data-baseweb="tab"][aria-selected="true"] {
    color: var(--blue) !important;
}

div[data-baseweb="tab-highlight"] {
    background: var(--blue) !important;
}

div[data-baseweb="tab-border"] {
    background: var(--border) !important;
}

/* METRICS */

div[data-testid="stMetric"] {
    background: var(--panel) !important;
    border: 1px solid var(--border);
    border-radius: 9px;
    padding: 15px;
    box-shadow: none;
}

div[data-testid="stMetricLabel"] {
    color: var(--muted) !important;
    font-family: monospace;
    font-size: 10px;
    letter-spacing: .8px;
}

div[data-testid="stMetricValue"] {
    color: var(--text) !important;
    font-weight: 750;
}

div[data-testid="stMetricDelta"] {
    color: var(--blue) !important;
}

/* BUTTONS */

.stButton > button {
    background: var(--panel) !important;
    color: var(--text) !important;
    border: 1px solid var(--border) !important;
    border-radius: 7px;
    min-height: 42px;
    font-family: monospace;
    font-weight: 600;
    letter-spacing: 1px;
    transition: .2s ease;
}

.stButton > button:hover {
    background: var(--panel-hover) !important;
    border-color: var(--blue) !important;
    color: var(--blue) !important;
}

.stButton > button[kind="primary"] {
    background: var(--blue-dark) !important;
    color: #FFFFFF !important;
    border-color: var(--blue-dark) !important;
}

.stButton > button[kind="primary"]:hover {
    background: #0369A1 !important;
    border-color: var(--blue) !important;
}

/* STATUS MESSAGES */

div[data-testid="stAlert"] {
    background: #0C1928 !important;
    border: 1px solid var(--border);
    border-radius: 8px;
    color: var(--text) !important;
}

div[data-testid="stAlert"] p {
    color: var(--text) !important;
}

/* FILE UPLOADER */

[data-testid="stFileUploader"] {
    background: var(--panel);
    border: 1px dashed #334B65;
    border-radius: 9px;
}

/* TABLE */

[data-testid="stDataFrame"] {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 8px;
    overflow: hidden;
}

/* CODE BLOCKS */

[data-testid="stCodeBlock"] {
    border: 1px solid var(--border);
    border-radius: 8px;
}

/* PROGRESS */

.stProgress > div > div > div {
    background: var(--blue) !important;
}

/* DIVIDERS */

hr {
    border-color: var(--border) !important;
}

/* CUSTOM LABELS */

.eyebrow {
    color: var(--blue);
    font-family: monospace;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 2px;
}

.small-footer {
    color: var(--muted);
    font-family: monospace;
    font-size: 10px;
    letter-spacing: 1px;
}

/* RESPONSIVE */

@media(max-width: 768px) {
    .block-container {
        padding: 1rem;
    }

    .brand-title {
        font-size: 20px;
        letter-spacing: 4px;
    }
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# SQLITE BLACKBOX
# ============================================================

def db_connect():

    conn = sqlite3.connect(
        DB_PATH,
        timeout=20,
        check_same_thread=False
    )

    conn.execute("PRAGMA journal_mode=WAL")

    conn.execute("""
        CREATE TABLE IF NOT EXISTS mission_blackbox (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
            flight_state TEXT,
            latitude REAL,
            longitude REAL,
            altitude_m REAL,
            fsm_lock_counter INTEGER,
            dispatch_status TEXT
        )
    """)

    conn.commit()
    return conn


def log_event(
    conn,
    state,
    lat=None,
    lon=None,
    altitude=None,
    lock=0,
    status="PENDING"
):

    conn.execute("""
        INSERT INTO mission_blackbox (
            flight_state,
            latitude,
            longitude,
            altitude_m,
            fsm_lock_counter,
            dispatch_status
        )
        VALUES (?, ?, ?, ?, ?, ?)
    """, (
        state,
        lat,
        lon,
        altitude,
        lock,
        status
    ))

    conn.commit()


# ============================================================
# ONNX CUDA MODEL
# ============================================================

@st.cache_resource(show_spinner="Loading YOLO26 ONNX CUDA...")

def load_model(model_path: str, modified_ns: int):

    del modified_ns

    if not Path(model_path).is_file():
        raise FileNotFoundError("best.onnx missing")

    if hasattr(ort, "preload_dlls"):
        ort.preload_dlls(directory="")

    options = ort.SessionOptions()

    options.graph_optimization_level = (
        ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    )

    options.execution_mode = (
        ort.ExecutionMode.ORT_SEQUENTIAL
    )

    session = ort.InferenceSession(
        model_path,
        sess_options=options,
        providers=[
            "CUDAExecutionProvider",
            "CPUExecutionProvider"
        ]
    )

    model_input = session.get_inputs()[0]
    model_output = session.get_outputs()[0]

    if list(model_input.shape) != [1, 3, 640, 640]:
        raise RuntimeError(
            f"Unexpected input shape: {model_input.shape}"
        )

    if len(model_output.shape) != 3:
        raise RuntimeError(
            f"Unexpected output shape: {model_output.shape}"
        )

    if model_output.shape[1] != 5:
        raise RuntimeError(
            f"Unexpected single-class output: {model_output.shape}"
        )

    return session


# ============================================================
# FRAME NORMALIZATION
# ============================================================

def normalize_frame(frame):

    h, w = frame.shape[:2]

    scale = min(
        WIDTH / w,
        HEIGHT / h
    )

    new_w = max(1, round(w * scale))
    new_h = max(1, round(h * scale))

    resized = cv2.resize(
        frame,
        (new_w, new_h),
        interpolation=cv2.INTER_LINEAR
    )

    canvas = np.full(
        (HEIGHT, WIDTH, 3),
        114,
        dtype=np.uint8
    )

    x = (WIDTH - new_w) // 2
    y = (HEIGHT - new_h) // 2

    canvas[
        y:y + new_h,
        x:x + new_w
    ] = resized

    return canvas


# ============================================================
# PREPROCESSING
# ============================================================

def preprocess(frame):

    original_h, original_w = frame.shape[:2]

    scale = min(
        INPUT_SIZE / original_w,
        INPUT_SIZE / original_h
    )

    new_w = int(round(original_w * scale))
    new_h = int(round(original_h * scale))

    resized = cv2.resize(
        frame,
        (new_w, new_h),
        interpolation=cv2.INTER_LINEAR
    )

    pad_w = INPUT_SIZE - new_w
    pad_h = INPUT_SIZE - new_h

    left = pad_w // 2
    right = pad_w - left

    top = pad_h // 2
    bottom = pad_h - top

    padded = cv2.copyMakeBorder(
        resized,
        top,
        bottom,
        left,
        right,
        cv2.BORDER_CONSTANT,
        value=(114, 114, 114)
    )

    rgb = cv2.cvtColor(
        padded,
        cv2.COLOR_BGR2RGB
    )

    tensor = rgb.astype(np.float32) / 255.0

    tensor = np.transpose(
        tensor,
        (2, 0, 1)
    )

    tensor = np.expand_dims(
        tensor,
        axis=0
    )

    tensor = np.ascontiguousarray(tensor)

    geometry = {
        "scale": scale,
        "left": left,
        "top": top,
        "width": original_w,
        "height": original_h
    }

    return tensor, geometry


# ============================================================
# YOLO26 POSTPROCESSING
# Expected output: (1, 5, 8400)
# ============================================================

def postprocess(raw_output, geometry, conf_threshold=CONFIDENCE):

    predictions = np.squeeze(
        np.asarray(raw_output)
    )

    if predictions.ndim != 2:
        raise RuntimeError(
            f"Invalid output: {predictions.shape}"
        )

    if predictions.shape[0] == 5:
        predictions = predictions.T

    if predictions.shape[1] != 5:
        raise RuntimeError(
            f"Expected five values: {predictions.shape}"
        )

    boxes = predictions[:, :4]
    scores = predictions[:, 4]

    valid = (
        np.isfinite(boxes).all(axis=1)
        & np.isfinite(scores)
        & (scores >= conf_threshold)
    )

    boxes = boxes[valid]
    scores = scores[valid]

    if len(boxes) == 0:
        return []

    scale = geometry["scale"]
    left = geometry["left"]
    top = geometry["top"]

    original_w = geometry["width"]
    original_h = geometry["height"]

    nms_boxes = []
    nms_scores = []
    mapped_boxes = []

    for box, score in zip(boxes, scores):

        cx, cy, bw, bh = map(float, box)

        if bw <= 0 or bh <= 0:
            continue

        x1 = int(np.clip(
            (cx - bw / 2 - left) / scale,
            0,
            original_w - 1
        ))

        y1 = int(np.clip(
            (cy - bh / 2 - top) / scale,
            0,
            original_h - 1
        ))

        x2 = int(np.clip(
            (cx + bw / 2 - left) / scale,
            0,
            original_w - 1
        ))

        y2 = int(np.clip(
            (cy + bh / 2 - top) / scale,
            0,
            original_h - 1
        ))

        box_w = x2 - x1
        box_h = y2 - y1

        if box_w <= 1 or box_h <= 1:
            continue

        nms_boxes.append([
            x1,
            y1,
            box_w,
            box_h
        ])

        nms_scores.append(float(score))

        mapped_boxes.append(
            (x1, y1, x2, y2)
        )

    if not nms_boxes:
        return []

    indices = cv2.dnn.NMSBoxes(
        nms_boxes,
        nms_scores,
        conf_threshold,
        NMS_THRESHOLD
    )

    if len(indices) == 0:
        return []

    indices = np.asarray(indices).reshape(-1)

    detections = []

    for idx in indices:

        detections.append({
            "box": mapped_boxes[int(idx)],
            "confidence": nms_scores[int(idx)]
        })

    detections.sort(
        key=lambda item: item["confidence"],
        reverse=True
    )

    return detections


# ============================================================
# INFERENCE
# ============================================================

def run_inference(frame, session, input_name, conf_threshold=CONFIDENCE):

    start = time.perf_counter()

    tensor, geometry = preprocess(frame)

    output = session.run(
        None,
        {input_name: tensor}
    )[0]

    detections = postprocess(
        output,
        geometry,
        conf_threshold=conf_threshold
    )

    latency = (
        time.perf_counter() - start
    ) * 1000

    return detections, latency


# ============================================================
# LIVE WEBCAM HELPER
# ============================================================

def open_webcam(camera_index: int):

    # Prefer DirectShow on Windows for faster camera startup
    if os.name == "nt":
        cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
    else:
        cap = cv2.VideoCapture(camera_index)

    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(camera_index)

    if cap.isOpened():
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    return cap


# ============================================================
# OPTICAL HUD
# ============================================================

def draw_hud(frame, detections):

    output = frame.copy()

    h, w = output.shape[:2]

    cx = w // 2
    cy = h // 2

    error = None
    best = detections[0] if detections else None

    # Alignment tolerance circle
    cv2.circle(
        output,
        (cx, cy),
        LOCK_RADIUS,
        (0, 210, 255),
        1,
        cv2.LINE_AA
    )

    cv2.drawMarker(
        output,
        (cx, cy),
        (0, 210, 255),
        cv2.MARKER_CROSS,
        24,
        2
    )

    if best:

        x1, y1, x2, y2 = best["box"]

        bx = (x1 + x2) // 2
        by = (y1 + y2) // 2

        error = float(
            np.hypot(
                bx - cx,
                by - cy
            )
        )

        aligned = error <= LOCK_RADIUS

        color = (
            (70, 220, 140)
            if aligned
            else (0, 165, 255)
        )

        cv2.rectangle(
            output,
            (x1, y1),
            (x2, y2),
            color,
            2
        )

        cv2.putText(
            output,
            f"AeroDrop_A {best['confidence']:.2f} | {error:.1f}px",
            (max(8, x1), max(22, y1 - 9)),
            cv2.FONT_HERSHEY_SIMPLEX,
            .5,
            color,
            2,
            cv2.LINE_AA
        )

    cv2.putText(
        output,
        "OPTICAL GUIDANCE",
        (14, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        .55,
        (255, 255, 255),
        1,
        cv2.LINE_AA
    )

    return output, error, best


# ============================================================
# FSM
# ============================================================

def update_fsm(counter, error, enabled):

    valid = (
        enabled
        and error is not None
        and error <= LOCK_RADIUS
    )

    if valid:
        return min(LOCK_FRAMES, counter + 1)

    return 0


# ============================================================
# MARKER COMPOSITING
# ============================================================

def composite_marker(frame, marker, x, y, size):

    h, w = frame.shape[:2]

    size = min(size, w, h)

    x = int(np.clip(x, 0, w - size))
    y = int(np.clip(y, 0, h - size))

    resized = cv2.resize(
        marker,
        (size, size),
        interpolation=cv2.INTER_AREA
    )

    roi = frame[
        y:y + size,
        x:x + size
    ]

    if resized.ndim == 3 and resized.shape[2] == 4:

        alpha = (
            resized[:, :, 3:4].astype(np.float32)
            / 255.0
        )

        blended = (
            alpha * resized[:, :, :3]
            + (1 - alpha) * roi
        )

        frame[
            y:y + size,
            x:x + size
        ] = blended.astype(np.uint8)

    else:

        frame[
            y:y + size,
            x:x + size
        ] = resized[:, :, :3]

    return frame


# ============================================================
# SYNTHETIC SIMULATION CAMERA
# ============================================================

def create_simulation_frame(tick, marker):

    rng = np.random.default_rng(1000 + tick)

    frame = np.full(
        (HEIGHT, WIDTH, 3),
        (145, 155, 165),
        dtype=np.uint8
    )

    noise = rng.normal(
        0,
        4,
        frame.shape
    ).astype(np.int16)

    frame = np.clip(
        frame.astype(np.int16) + noise,
        0,
        255
    ).astype(np.uint8)

    for x in range(0, WIDTH, 80):
        cv2.line(
            frame,
            (x, 0),
            (x, HEIGHT),
            (125, 135, 145),
            1
        )

    for y in range(0, HEIGHT, 80):
        cv2.line(
            frame,
            (0, y),
            (WIDTH, y),
            (125, 135, 145),
            1
        )

    if tick >= 24:

        size = min(
            340,
            80 + (tick - 24) * 16
        )

        offset_x = (41 - tick) * 5
        offset_y = (41 - tick) * 3

        x = WIDTH // 2 - size // 2 + offset_x
        y = HEIGHT // 2 - size // 2 + offset_y

        frame = composite_marker(
            frame,
            marker,
            x,
            y,
            size
        )

    return frame


# ============================================================
# ROUTE
# ============================================================

def get_route(tick=None):

    lats = np.linspace(
        ORIGIN[0],
        DESTINATION[0],
        TICKS
    )

    lons = np.linspace(
        ORIGIN[1],
        DESTINATION[1],
        TICKS
    )

    if tick is not None:
        lats = lats[:tick + 1]
        lons = lons[:tick + 1]

    return pd.DataFrame({
        "lat": lats,
        "lon": lons
    })


# ============================================================
# TELEMETRY
# ============================================================

def telemetry_at(tick):

    if tick < 24:

        phase = "GPS TRANSIT"
        altitude = 65.0
        speed = 58.0

    elif tick < 34:

        phase = "DESCENT APPROACH"

        progress = (tick - 24) / 9

        altitude = 65.0 - 50.0 * progress
        speed = 58.0 - 53.0 * progress

    elif tick < 37:

        phase = "TERMINAL DESCENT"

        progress = (tick - 34) / 2

        altitude = 15.0 - 11.8 * progress
        speed = 5.0 - 4.7 * progress

    else:

        phase = "OPTICAL HOLD"
        altitude = 3.2
        speed = 0.3

    battery = max(
        75,
        98 - int(tick * 0.3)
    )

    return phase, altitude, speed, battery


# ============================================================
# LOAD SYSTEM
# ============================================================

session = None
model_error = None
providers = []
marker = None

try:

    if not MODEL_PATH.is_file():
        raise FileNotFoundError("best.onnx missing")

    if MODEL_PATH.stat().st_size < 1_000_000:
        raise RuntimeError("Invalid model file")

    if MARKER_PATH.is_file():

        marker = cv2.imread(
            str(MARKER_PATH),
            cv2.IMREAD_UNCHANGED
        )

        if marker is None:
            raise RuntimeError("Could not read marker.png")

    session = load_model(
        str(MODEL_PATH),
        MODEL_PATH.stat().st_mtime_ns
    )

    providers = session.get_providers()
    input_name = session.get_inputs()[0].name

except Exception as exc:

    model_error = str(exc)


# ============================================================
# HEADER - st.html BYPASSES MARKDOWN CODE BLOCK PARSING
# ============================================================

left, right = st.columns([3, 1])

with left:

    st.html("""
    <div style="
        display:flex;
        align-items:center;
        gap:14px;
        padding:6px 0 12px;
    ">
        <div style="
            width:46px;
            height:46px;
            flex-shrink:0;
            border:1.5px solid #1687D9;
            border-radius:12px;
            background:#0C1523;
            display:flex;
            align-items:center;
            justify-content:center;
            color:#38BDF8;
            font-family:Inter,sans-serif;
            font-size:28px;
            font-weight:900;
        ">A</div>

        <div>
            <div style="
                color:#F1F5F9;
                font-family:Inter,sans-serif;
                font-size:25px;
                font-weight:900;
                letter-spacing:5px;
                line-height:1.6;
                padding:2px 2px 4px;
                white-space:nowrap;
            ">AERODROP</div>

            <div style="
                color:#38BDF8;
                font-family:monospace;
                font-size:10px;
                letter-spacing:2px;
                margin-top:2px;
            ">GROUND CONTROL STATION</div>
        </div>
    </div>
    """)

with right:

    st.html("""
    <div style="
        text-align:right;
        padding-top:10px;
    ">
        <div style="
            color:#38BDF8;
            font-family:monospace;
            font-size:10px;
            letter-spacing:1.5px;
        ">● LOCAL SIMULATION</div>

        <div style="margin-top:14px;">
            <a href="http://127.0.0.1:8000/"
               style="
                    color:#38BDF8;
                    font-family:monospace;
                    font-size:11px;
                    font-weight:700;
                    letter-spacing:2px;
                    text-decoration:none;
               ">← HOME</a>
        </div>
    </div>
    """)

st.markdown(
    '<div style="height:1px;background:#1E3045;margin:8px 0 24px;"></div>',
    unsafe_allow_html=True
)


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.markdown("### SYSTEM")

    if session is not None:

        st.success("ONNX model loaded")

        if providers and providers[0] == "CUDAExecutionProvider":
            st.success("CUDA provider selected")
        else:
            st.warning("CUDA provider not first")

    else:

        st.error("Model unavailable")
        st.caption(model_error)

    if marker is not None:
        st.success("Landing marker loaded")
    else:
        st.warning("Landing marker missing")

    st.divider()

    st.markdown("### ROUTE")

    st.caption("ORIGIN")
    st.code("NES Bus Stand · Yelahanka")

    st.caption("DESTINATION")
    st.code("Presidency University · Rajanakunte")

    st.caption("9.9 km · 65 m AGL nominal cruise")

    st.divider()

    st.markdown("### MODEL")

    st.code("YOLO26n · ONNX")

    st.caption("INPUT  640 × 640")
    st.caption("OUTPUT  1 × 5 × 8400")

    st.divider()

    st.markdown("### GUIDANCE")

    st.code("60 px · 5 frames")

    st.caption(
        "Homepage · "
        + ("ACTIVE" if HOME_SERVER is not None else "PORT 8000 UNAVAILABLE")
    )


if session is None:

    st.error(
        "Unable to initialize model. Check best.onnx and CUDA dependencies."
    )

    st.stop()


# ============================================================
# MAIN TABS
# ============================================================

mission_tab, vision_tab, live_tab, blackbox_tab = st.tabs([
    "MISSION",
    "VISION",
    "LIVE",
    "BLACKBOX"
])


# ============================================================
# MISSION TAB
# ============================================================

with mission_tab:

    st.markdown("### Yelahanka  →  Presidency University")

    p1, p2, p3 = st.columns(3)

    with p1:
        st.metric("01 · TRANSIT", "65 m", "GPS")

    with p2:
        st.metric("02 · APPROACH", "15 m", "DESCENT")

    with p3:
        st.metric("03 · TERMINAL", "3.2 m", "OPTICAL")

    st.write("")

    run_mission = st.button(
        "▶  RUN MISSION",
        type="primary",
        use_container_width=True,
        disabled=(marker is None)
    )

    if run_mission:

        conn = db_connect()

        lock = 0
        authorization_recorded = False

        metrics = st.columns(5)

        phase_metric = metrics[0].empty()
        altitude_metric = metrics[1].empty()
        speed_metric = metrics[2].empty()
        battery_metric = metrics[3].empty()
        lock_metric = metrics[4].empty()

        map_col, hud_col = st.columns([1, 1])

        map_holder = map_col.empty()
        hud_holder = hud_col.empty()

        progress = st.progress(0)

        status_holder = st.empty()

        latitudes = np.linspace(
            ORIGIN[0],
            DESTINATION[0],
            TICKS
        )

        longitudes = np.linspace(
            ORIGIN[1],
            DESTINATION[1],
            TICKS
        )

        try:

            for tick in range(TICKS):

                phase, altitude, speed, battery = telemetry_at(tick)

                lat = float(latitudes[tick])
                lon = float(longitudes[tick])

                frame = create_simulation_frame(
                    tick,
                    marker
                )

                detections, latency = run_inference(
                    frame,
                    session,
                    input_name
                )

                annotated, error, best = draw_hud(
                    frame,
                    detections
                )

                lock = update_fsm(
                    lock,
                    error,
                    enabled=(tick >= 37)
                )

                newly_authorized = (
                    lock == LOCK_FRAMES
                    and not authorization_recorded
                )

                if newly_authorized:
                    authorization_recorded = True

                dispatch = (
                    "SIMULATED_RELEASE_AUTHORIZED"
                    if newly_authorized
                    else (
                        "AUTHORIZATION_RECORDED"
                        if authorization_recorded
                        else "NOT_AUTHORIZED"
                    )
                )

                log_event(
                    conn,
                    phase,
                    lat,
                    lon,
                    altitude,
                    lock,
                    dispatch
                )

                phase_metric.metric("FLIGHT PHASE", phase)
                altitude_metric.metric("ALTITUDE", f"{altitude:.1f} m")
                speed_metric.metric("SPEED", f"{speed:.1f} km/h")
                battery_metric.metric("BATTERY", f"{battery}%")
                lock_metric.metric("FSM LOCK", f"{lock}/{LOCK_FRAMES}")

                if tick % 3 == 0 or tick == TICKS - 1:

                    map_holder.map(
                        get_route(tick),
                        zoom=12
                    )

                hud_holder.image(
                    cv2.cvtColor(
                        annotated,
                        cv2.COLOR_BGR2RGB
                    ),
                    width="stretch"
                )

                progress.progress(
                    (tick + 1) / TICKS
                )

                if authorization_recorded:

                    status_holder.success(
                        "5/5 LOCK · SIMULATED RELEASE AUTHORIZED"
                    )

                else:

                    status_holder.info(
                        f"{phase} · "
                        f"{'TARGET DETECTED' if best else 'SEARCHING'} · "
                        f"{latency:.1f} ms"
                    )

                time.sleep(0.10)

        except Exception as exc:

            st.error(f"Mission interrupted: {exc}")

        finally:

            conn.close()

        if authorization_recorded:

            st.success(
                "MISSION COMPLETE · SIMULATED AUTHORIZATION RECORDED"
            )

        else:

            st.warning(
                "Mission ended without satisfying five consecutive frames."
            )


# ============================================================
# VISION TAB
# ============================================================

with vision_tab:

    st.markdown("### Optical target detection")

    uploaded_video = st.file_uploader(
        "SELECT DRONE VIDEO",
        type=["mp4", "mov", "avi", "mkv"]
    )

    if uploaded_video is not None:

        if st.button(
            "▶  PROCESS VIDEO",
            type="primary",
            use_container_width=True
        ):

            temp_path = None
            cap = None

            conn = db_connect()

            lock = 0
            alignment_observed = False

            frame_no = 0
            total_frames = 0

            latencies = []

            image_holder = st.empty()

            metric_cols = st.columns(4)

            frame_metric = metric_cols[0].empty()
            detection_metric = metric_cols[1].empty()
            error_metric = metric_cols[2].empty()
            fsm_metric = metric_cols[3].empty()

            progress = st.progress(0)

            wall_start = time.perf_counter()

            try:

                suffix = Path(uploaded_video.name).suffix or ".mp4"

                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=suffix
                ) as temp_file:

                    temp_file.write(
                        uploaded_video.getbuffer()
                    )

                    temp_path = temp_file.name

                cap = cv2.VideoCapture(temp_path)

                if not cap.isOpened():
                    raise RuntimeError("Unable to open video")

                total_frames = int(
                    cap.get(cv2.CAP_PROP_FRAME_COUNT)
                )

                while True:

                    ok, raw_frame = cap.read()

                    if not ok:
                        break

                    frame_no += 1

                    # Standardize the camera coordinate system.
                    frame = normalize_frame(raw_frame)

                    detections, latency = run_inference(
                        frame,
                        session,
                        input_name
                    )

                    latencies.append(latency)

                    annotated, error, best = draw_hud(
                        frame,
                        detections
                    )

                    previous_lock = lock

                    lock = update_fsm(
                        lock,
                        error,
                        enabled=True
                    )

                    if lock == LOCK_FRAMES:
                        alignment_observed = True

                    frame_metric.metric("FRAME", frame_no)

                    detection_metric.metric(
                        "DETECTION",
                        "YES" if best else "NO"
                    )

                    error_metric.metric(
                        "PIXEL ERROR",
                        f"{error:.1f} px" if error is not None else "--"
                    )

                    fsm_metric.metric(
                        "FSM LOCK",
                        f"{lock}/{LOCK_FRAMES}"
                    )

                    if (
                        frame_no == 1
                        or frame_no % 3 == 0
                        or frame_no == total_frames
                    ):

                        image_holder.image(
                            cv2.cvtColor(
                                annotated,
                                cv2.COLOR_BGR2RGB
                            ),
                            width="stretch"
                        )

                    if (
                        frame_no == 1
                        or frame_no % 10 == 0
                        or previous_lock != lock
                    ):

                        log_event(
                            conn,
                            "OPTICAL_VIDEO_REPLAY",
                            lock=lock,
                            status=(
                                "REPLAY_LOCK_PATTERN_OBSERVED"
                                if alignment_observed
                                else "REPLAY_ANALYSIS"
                            )
                        )

                    if total_frames > 0:

                        progress.progress(
                            min(frame_no / total_frames, 1.0)
                        )

            except Exception as exc:

                st.error(f"Video processing failed: {exc}")

            finally:

                if cap is not None:
                    cap.release()

                conn.close()

                if temp_path and os.path.exists(temp_path):
                    os.remove(temp_path)

            if frame_no > 0:

                elapsed = max(
                    time.perf_counter() - wall_start,
                    0.001
                )

                mean_latency = float(np.mean(latencies))
                p95_latency = float(np.percentile(latencies, 95))

                a, b, c, d = st.columns(4)

                a.metric("PROCESSED FRAMES", frame_no)

                b.metric("MEAN PIPELINE", f"{mean_latency:.2f} ms")

                c.metric("P95 PIPELINE", f"{p95_latency:.2f} ms")

                d.metric("REPLAY FPS", f"{frame_no / elapsed:.2f}")

            if alignment_observed:

                st.success(
                    "Five consecutive centered frames observed in replay."
                )

            else:

                st.warning(
                    "Five-frame alignment condition not observed."
                )

            st.caption(
                "Video replay only · No physical release."
            )


# ============================================================
# LIVE WEBCAM TAB
# ============================================================

with live_tab:

    st.markdown("### Live optical guidance (Webcam)")

    c1, c2, c3, c4 = st.columns([1, 1.5, 1, 1])

    with c1:
        camera_index = st.selectbox(
            "CAMERA INDEX",
            options=[0, 1, 2],
            index=0,
            key="live_cam_idx"
        )

    with c2:
        live_conf = st.slider(
            "CONFIDENCE THRESHOLD",
            min_value=0.20,
            max_value=0.90,
            value=CONFIDENCE,
            step=0.05,
            key="live_conf_slider"
        )

    with c3:
        mirror_cam = st.checkbox(
            "Mirror preview",
            value=False,
            key="live_mirror"
        )

    with c4:
        log_live_db = st.checkbox(
            "Log to Blackbox",
            value=True,
            key="live_log_db"
        )

    run_live = st.toggle(
        "START LIVE CAMERA",
        value=False,
        key="live_run_toggle"
    )

    st.caption(
        "Show marker.png on your phone screen in front of the webcam "
        "(keep phone brightness around 50–65% to avoid glare)."
    )

    if run_live:

        cap = open_webcam(int(camera_index))

        if not cap.isOpened():

            st.error(
                f"Unable to open webcam index {camera_index}. "
                "Close any other app using the camera or try Camera Index 1."
            )

        else:

            conn = db_connect() if log_live_db else None

            live_image_holder = st.empty()
            live_status_holder = st.empty()

            m_cols = st.columns(5)

            live_det_metric = m_cols[0].empty()
            live_err_metric = m_cols[1].empty()
            live_fsm_metric = m_cols[2].empty()
            live_lat_metric = m_cols[3].empty()
            live_fps_metric = m_cols[4].empty()

            lock = 0
            frame_no = 0
            fps_start = time.perf_counter()

            try:

                while True:

                    ok, raw_frame = cap.read()

                    if not ok:
                        st.warning("Camera frame read failed. Stopping live feed.")
                        break

                    frame_no += 1

                    if mirror_cam:
                        raw_frame = cv2.flip(raw_frame, 1)

                    frame = normalize_frame(raw_frame)

                    detections, latency = run_inference(
                        frame,
                        session,
                        input_name,
                        conf_threshold=live_conf
                    )

                    annotated, error, best = draw_hud(
                        frame,
                        detections
                    )

                    previous_lock = lock

                    lock = update_fsm(
                        lock,
                        error,
                        enabled=True
                    )

                    live_locked_now = (lock == LOCK_FRAMES)

                    badge_color = (70, 220, 140) if live_locked_now else (56, 189, 248)
                    cv2.putText(
                        annotated,
                        f"LIVE | FSM {lock}/{LOCK_FRAMES}",
                        (WIDTH - 175, 24),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        badge_color,
                        2,
                        cv2.LINE_AA
                    )

                    live_image_holder.image(
                        cv2.cvtColor(
                            annotated,
                            cv2.COLOR_BGR2RGB
                        ),
                        width="stretch"
                    )

                    elapsed = max(time.perf_counter() - fps_start, 0.001)
                    live_fps = frame_no / elapsed

                    live_det_metric.metric("DETECTION", "YES" if best else "NO")
                    live_err_metric.metric(
                        "PIXEL ERROR",
                        f"{error:.1f} px" if error is not None else "--"
                    )
                    live_fsm_metric.metric("FSM LOCK", f"{lock}/{LOCK_FRAMES}")
                    live_lat_metric.metric("PIPELINE", f"{latency:.1f} ms")
                    live_fps_metric.metric("LIVE FPS", f"{live_fps:.1f}")

                    if live_locked_now:
                        live_status_holder.success(
                            "5/5 LOCK · LIVE ALIGNMENT VERIFIED (NO PHYSICAL RELEASE)"
                        )
                    elif best is not None and error is not None and error > LOCK_RADIUS:
                        live_status_holder.warning(
                            f"MARKER DETECTED OFF-CENTER ({error:.1f} px > {LOCK_RADIUS} px) · FSM RESET TO 0/5"
                        )
                    elif best is not None:
                        live_status_holder.info(
                            f"ALIGNING · {lock}/{LOCK_FRAMES} CONSECUTIVE CENTERED FRAMES"
                        )
                    else:
                        live_status_holder.info(
                            "SEARCHING FOR LANDING MARKER..."
                        )

                    if conn is not None and (
                        frame_no == 1
                        or previous_lock != lock
                        or frame_no % 30 == 0
                    ):
                        log_event(
                            conn,
                            "LIVE_WEBCAM_FEED",
                            lock=lock,
                            status=(
                                "LIVE_LOCK_ACTIVE"
                                if live_locked_now
                                else "LIVE_TRACKING"
                            )
                        )

            finally:

                cap.release()
                if conn is not None:
                    conn.close()


# ============================================================
# BLACKBOX TAB
# ============================================================

with blackbox_tab:

    st.markdown("### Mission records")

    conn = db_connect()

    total_records = conn.execute(
        "SELECT COUNT(*) FROM mission_blackbox"
    ).fetchone()[0]

    logs = pd.read_sql_query("""
        SELECT
            id,
            timestamp,
            flight_state,
            latitude,
            longitude,
            altitude_m,
            fsm_lock_counter,
            dispatch_status
        FROM mission_blackbox
        ORDER BY id DESC
        LIMIT 1000
    """, conn)

    conn.close()

    st.metric(
        "TOTAL EVENTS",
        f"{total_records:,}"
    )

    if logs.empty:

        st.caption("No mission records yet.")

    else:

        st.dataframe(
            logs,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "EXPORT CSV",
            logs.to_csv(index=False).encode("utf-8"),
            file_name="aerodrop_blackbox.csv",
            mime="text/csv"
        )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.markdown(
    '<div class="small-footer">'
    'AERODROP · ONNX CUDA · LOCAL SIMULATION · NO LIVE FLIGHT CONTROL'
    '</div>',
    unsafe_allow_html=True
)