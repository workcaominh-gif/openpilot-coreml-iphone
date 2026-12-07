"""Run openpilot's driving-vision ONNX on a video and draw lane lines, road edges, the blue path ribbon and the lead distance.

  python scripts/render_demo.py VIDEO.mp4 OUT.mp4 --onnx driving_vision.onnx [--focal 910] [--horizon 0.5] [--start 0] [--seconds 12]

The camera focal length (pixels) and the horizon row (0..1 from the top) set the warp into the model's virtual cameras.
For comma2k19 (1164x874) openpilot's own values are focal 910 and horizon 0.5. ONNX Runtime on CPU only; no GPU, no Core ML.
"""
import argparse, collections, json, subprocess, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np, cv2, onnxruntime as ort
from openpilot_coreml import geometry as g

ap = argparse.ArgumentParser()
ap.add_argument("video"); ap.add_argument("out"); ap.add_argument("--onnx", required=True)
ap.add_argument("--focal", type=float, default=910.0); ap.add_argument("--horizon", type=float, default=0.5)
ap.add_argument("--start", type=float, default=0.0); ap.add_argument("--seconds", type=float, default=12.0)
ap.add_argument("--log", default=None, help="optional JSON with per-frame lead / speed / timing")
a = ap.parse_args()

so = ort.SessionOptions(); so.intra_op_num_threads = 4
sess = ort.InferenceSession(a.onnx, so, providers=["CPUExecutionProvider"])
sl = g.output_slices(sess)
cap = cv2.VideoCapture(a.video); W, H = int(cap.get(3)), int(cap.get(4)); fps = cap.get(5) or 20.0
cap.set(cv2.CAP_PROP_POS_MSEC, a.start * 1000)
mn, mw = g.warp_maps(g.NARROW, a.focal, a.horizon, W, H), g.warp_maps(g.WIDE, a.focal, a.horizon, W, H)
raw = Path(a.out).with_suffix(".raw.mp4")
writer = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
hist = collections.deque(maxlen=int(round(0.2 * fps)) + 1)     # the frame 0.2 s before is the model's second input
log, ms = [], []
for k in range(int(a.seconds * fps)):
    ok, bgr = cap.read()
    if not ok: break
    t0 = time.perf_counter()
    hist.append((g.pack_yuv(g.warp(bgr, mn)), g.pack_yuv(g.warp(bgr, mw))))
    old, new = hist[0], hist[-1]
    out = sess.run(None, {"img": np.concatenate([old[0], new[0]])[None], "big_img": np.concatenate([old[1], new[1]])[None]})[0][0].astype(np.float32)
    ms.append((time.perf_counter() - t0) * 1000)
    d = g.decode(out, sl)
    vis = bgr.copy(); over = bgr.copy()
    def poly(x, y, z, color, w):
        pts, okp = g.project(x, y, z, a.focal, a.horizon, W, H)
        pts = pts[okp & (np.asarray(x) > 2)]
        if len(pts) >= 2: cv2.polylines(vis, [pts.astype(np.int32).reshape(-1, 1, 2)], False, color, w, cv2.LINE_AA)
    rb = g.ribbon_polygon(d, a.focal, a.horizon, W, H)
    if rb is not None:
        lp, rp, _ = rb
        cv2.fillPoly(over, [np.concatenate([lp, rp[::-1]]).astype(np.int32)], (230, 140, 30))   # BGR: blue
        vis = cv2.addWeighted(over, 0.45, vis, 0.55, 0)
    h = d["cam_height"] if 0.6 < d["cam_height"] < 2.5 else 1.3
    for i in range(4):
        v = int(90 + 165 * d["lane_p"][i]); poly(g.X_IDXS, d["lanes"][i, :, 0], d["lanes"][i, :, 1] * 0 + h, (v, v, v), 2)
    for i in range(2): poly(g.X_IDXS, d["edges"][i, :, 0], d["edges"][i, :, 1] * 0 + h, (40, 40, 230), 3)
    lx = float(d["lead"][0])
    if d["lead_p"] > 0.5 and 1 < lx < 200:
        p, okp = g.project([lx], [float(d["lead"][1])], [h - 0.8], a.focal, a.horizon, W, H)
        if okp[0]: cv2.putText(vis, f"{lx:.0f} m", (int(p[0, 0]) - 30, int(p[0, 1]) - 12), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 220, 255), 3, cv2.LINE_AA)
    cv2.putText(vis, f"openpilot v0.11.0 vision, ONNX CPU, {ms[-1]:.0f} ms", (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    writer.write(vis)
    log.append(dict(t=a.start + k / fps, lead_p=float(d["lead_p"]), lead_x=lx, speed_ms=float(d["speed"]), cam_height=float(d["cam_height"]), ms=ms[-1]))
writer.release()
subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(raw), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "26", "-vf", "scale=-2:540", a.out], check=True)
raw.unlink()
if a.log: Path(a.log).write_text(json.dumps(log))
print(f"frames {len(ms)}  onnx-cpu ms/frame (warp+pack+model) p50 {np.percentile(ms,50):.1f} p95 {np.percentile(ms,95):.1f}  -> {a.out}")
