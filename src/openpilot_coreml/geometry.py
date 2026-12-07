"""Camera -> model-frame warp, YUV420 packing, output decoding and the path ribbon.

Everything here follows what the iPhone app does (swift/OpenpilotModel.swift, swift/OpenpilotRibbon.swift) and what
openpilot's v0.11.0 modeld does (docs/openpilot_model_notes.md). Frames: x ahead, y right, z down, origin at the camera.
"""
import base64, pickle
import numpy as np, cv2

X_IDXS = np.array([192 * (i / 32) ** 2 for i in range(33)])   # metres ahead of the 33 output points (0..192 m)
MODEL_W, MODEL_H = 512, 256
NARROW = dict(f=910.0, cx=256.0, cy=47.6)    # narrow virtual camera of the model
WIDE = dict(f=455.0, cx=256.0, cy=151.8)     # wide virtual camera of the model

def sigmoid(x): return 1 / (1 + np.exp(-x))

def pitch_from_horizon(horizon, focal, height):
    """Camera pitch against the road from the horizon row (0..1, top = 0): positive when the horizon is below the middle."""
    return np.arctan((horizon * height - height / 2) / focal)

def warp_maps(cam, focal, horizon, width, height):
    """cv2.remap maps that sample the real camera picture into one 512x256 virtual model camera, level with the road."""
    th = pitch_from_horizon(horizon, focal, height); c, s = np.cos(th), np.sin(th)
    u, v = np.meshgrid(np.arange(MODEL_W, dtype=np.float64), np.arange(MODEL_H, dtype=np.float64))
    x, y = (u - cam["cx"]) / cam["f"], (v - cam["cy"]) / cam["f"]
    yy, zz = y * c + s, -y * s + c
    return (width / 2 + focal * x / zz).astype(np.float32), (height / 2 + focal * yy / zz).astype(np.float32)

def warp(bgr, maps):
    return cv2.remap(bgr, maps[0], maps[1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)

def pack_yuv(warped_bgr):
    """512x256 BGR -> [6,128,256] uint8, openpilot's input layout: Y split into 4 sub-images (even/odd rows and columns), then U, V (BT.601 video range)."""
    yuv = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2YUV_I420)
    y, u, v = yuv[:256], yuv[256:320].reshape(128, 256), yuv[320:384].reshape(128, 256)
    return np.stack([y[0::2, 0::2], y[0::2, 1::2], y[1::2, 0::2], y[1::2, 1::2], u, v])

def output_slices(session_or_meta):
    """The model's own `output_slices` metadata (a base64 pickle of name -> slice)."""
    meta = session_or_meta.get_modelmeta().custom_metadata_map if hasattr(session_or_meta, "get_modelmeta") else session_or_meta
    return pickle.loads(base64.b64decode(meta["output_slices"]))

def mdn(raw, shape):
    """Mean and std of a mixture-density block: first half means, second half log-stds (clipped like openpilot's parser)."""
    n = raw.size // 2
    return raw[:n].reshape(shape), np.exp(np.clip(raw[n:2 * n], -20, 11)).reshape(shape)

def decode(out, sl):
    """The slices the app uses: 4 lane lines, 2 road edges (y, z at 33 distances), lane probabilities, the lead, ego pose, camera height."""
    o = {k: out[v] for k, v in sl.items()}
    lanes, _ = mdn(o["lane_lines"], (4, 33, 2)); edges, _ = mdn(o["road_edges"], (2, 33, 2))
    lead, lead_std = mdn(o["lead"], (3, 6, 4))
    pose, _ = mdn(o["pose"], (6,)); road, _ = mdn(o["road_transform"], (6,))
    return dict(lanes=lanes, lane_p=sigmoid(o["lane_lines_prob"])[1::2], edges=edges, lead=lead[0, 0], lead_std=lead_std[0, 0],
                lead_p=sigmoid(o["lead_prob"])[0], speed=pose[0], cam_height=road[2], hidden=o.get("hidden_state"))

def project(x, y, z, focal, horizon, width, height):
    """Road-frame points (x ahead, y right, z down, metres from the camera) -> picture pixels; second return = in front of the camera."""
    th = pitch_from_horizon(horizon, focal, height); c, s = np.cos(th), np.sin(th)
    x, y, z = (np.asarray(a, float) for a in (x, y, z))
    cy, cz = z * c + x * s, -z * s + x * c
    ok = cz > 0.5
    cz = np.where(ok, cz, 1.0)
    return np.stack([width / 2 + focal * y / cz, height / 2 + focal * cy / cz], -1), ok

# Ribbon rules from docs/GAPCAT_OP_RIBBON_LEAD.md (branch notes of 3 Dec 2026).
RIBBON_START, TIP_MAX, LEAD_MIN, LEAD_MAX = 4.5, 4.0, 6.0, 38.0

def ribbon_polygon(dec, focal, horizon, width, height, far=60.0):
    """Blue ribbon between openpilot's two lane lines of our lane (lines 1 and 2).

    Runs from 4.5 m to the lead's distance when the lead is 6..38 m ahead (the edges narrow to a tip over at most 4 m);
    a lead nearer than 6 m: no ribbon; a lead beyond 38 m or none: the full-length ribbon (to `far` metres).
    Returns (left_px, right_px, lead_distance_or_None) or None.
    """
    lane, lead = dec["lanes"], dec["lead"]
    d = float(lead[0]) if dec["lead_p"] > 0.5 and 1 < lead[0] < 200 else None
    if d is not None and d < LEAD_MIN: return None
    end = d if (d is not None and d <= LEAD_MAX) else far
    zs = np.linspace(RIBBON_START, end, 40)
    h = dec["cam_height"] if 0.6 < dec["cam_height"] < 2.5 else 1.3
    left_y, right_y = np.interp(zs, X_IDXS, lane[1, :, 0]), np.interp(zs, X_IDXS, lane[2, :, 0])
    if d is not None and d <= LEAD_MAX:                    # tip: the edges close in over the last metres
        tip = max(0.5, min(TIP_MAX, 0.3 * (d - RIBBON_START)))
        mid = float(np.clip(lead[1], left_y[-1], right_y[-1])) if left_y[-1] < right_y[-1] else float(left_y[-1])
        k = np.clip((zs - (d - tip)) / tip, 0, 1)
        left_y, right_y = left_y + (mid - left_y) * k, right_y + (mid - right_y) * k
    lp, lok = project(zs, left_y, np.full_like(zs, h), focal, horizon, width, height)
    rp, rok = project(zs, right_y, np.full_like(zs, h), focal, horizon, width, height)
    keep = lok & rok
    if keep.sum() < 4: return None
    return lp[keep], rp[keep], d
