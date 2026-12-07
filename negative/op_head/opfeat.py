# Reference copy of the openpilot hidden-state collision head (negative result). It imports private helper modules
# (vn_finetune, recall_eval) that are not in this repo, so it is NOT runnable here; it documents the model and loss.
# See docs/op_head_notes.md and the README.
"""Phone-parity openpilot features for the FCW op-head.

Port of ios/DistanceCamera/OpenpilotModel.swift: each frame is warped into the model's two virtual cameras
(narrow: focal 910, principal point (256, 47.6); wide: focal 455, (256, 151.8); 512x256, level with the road) from the
camera's focal length and horizon; the Core ML model (ios/DistanceCamera/Models/OpenpilotVision.mlpackage, the app's
own file) sees the newest pair plus the pair from 0.2 s before. Output `outputs` [1576]; slice hidden_state = 1064:1576.

Swift warps with CIPerspectiveCorrection on the four source corners of the 512x256 view (a projective map); here
cv2.getPerspectiveTransform on the same four corners + warpPerspective (bilinear, black outside).
Replay assumptions (CameraController.startReplay): focal = 800 px per 1920 px of the long side, horizon 0.5, no roll.
"""
import math
from pathlib import Path
import numpy as np, cv2

import os
MLPACKAGE = Path(os.environ.get("OPENPILOT_MLPACKAGE", "release/OpenpilotVision.mlpackage"))
HIDDEN = slice(1064, 1576)
NARROW = (910.0, 256.0, 47.6)
WIDE = (455.0, 256.0, 151.8)
REPLAY_FOCAL_1920, REPLAY_HORIZON = 800.0, 0.5


def pitch(horizon, focal, h):  # OpenpilotModel.pitch
    return math.atan((horizon - 0.5) * h / focal)


def source_point(u, v, fm, cxm, cym, focal, pit, w, h):  # OpenpilotModel.source
    x, y = (u - cxm) / fm, (v - cym) / fm
    c, s = math.cos(pit), math.sin(pit)
    cy, cz = y * c + s, -y * s + c
    return (w / 2 + focal * x / cz, h / 2 + focal * cy / cz)


def corners(view, focal, pit, w, h):
    fm, cxm, cym = view
    return np.float32([source_point(u, v, fm, cxm, cym, focal, pit, w, h) for u, v in ((0, 0), (512, 0), (512, 256), (0, 256))])


def warp(bgr, view, focal, pit):
    h, w = bgr.shape[:2]
    src = corners(view, focal, pit, w, h)
    dst = np.float32([(0, 0), (512, 0), (512, 256), (0, 256)])
    # warpPerspective with WARP_INVERSE_MAP maps output pixel -> source pixel, i.e. exactly Swift's direction.
    m = cv2.getPerspectiveTransform(dst, src)
    return cv2.warpPerspective(bgr, m, (512, 256), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


class SwiftWarp:
    """The app's own warp (ios/tools/op_warp, Core Image CIPerspectiveCorrection) as a subprocess; BGR in, BGR out."""
    BIN = os.environ.get("OP_WARP_BIN", "op_warp")  # a small CoreImage warp tool (not included)

    def __init__(self):
        import subprocess
        self.p = subprocess.Popen([self.BIN], stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0)

    def _read(self, n):
        buf = bytearray()
        while len(buf) < n:
            chunk = self.p.stdout.read(n - len(buf))
            if not chunk: raise RuntimeError("op_warp died")
            buf += chunk
        return bytes(buf)

    def __call__(self, bgr, focal_1920=REPLAY_FOCAL_1920, horizon=REPLAY_HORIZON):
        try: return self._once(bgr, focal_1920, horizon)
        except (BrokenPipeError, RuntimeError):  # the tool died on this frame: restart it once and retry
            print("op_warp died; restarting", flush=True); self.__init__(); return self._once(bgr, focal_1920, horizon)

    def _once(self, bgr, focal_1920, horizon):
        import struct
        h, w = bgr.shape[:2]
        rgba = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGBA)
        self.p.stdin.write(struct.pack("<IIdd", w, h, focal_1920, horizon) + rgba.tobytes())
        out = []
        for _ in range(2):
            a = np.frombuffer(self._read(512 * 256 * 4), np.uint8).reshape(256, 512, 4)
            out.append(np.ascontiguousarray(a[:, :, 2::-1]))  # RGBA -> BGR
        return out[0], out[1]


def warp_pair(bgr, focal_1920=REPLAY_FOCAL_1920, horizon=REPLAY_HORIZON):
    h, w = bgr.shape[:2]
    focal = focal_1920 * max(w, h) / 1920.0
    pit = pitch(horizon, focal, h)
    return warp(bgr, NARROW, focal, pit), warp(bgr, WIDE, focal, pit)


class OpenpilotCoreML:
    def __init__(self, compute_units="CPU_AND_GPU"):  # ALL (ANE) gave all-zero hidden state + abs-max 262 on some frames (fp16)
        import coremltools as ct
        self.model = ct.models.MLModel(str(MLPACKAGE), compute_units=getattr(ct.ComputeUnit, compute_units))

    def __call__(self, narrow_old, narrow_new, wide_old, wide_new):  # BGR uint8 512x256 each -> [1576] float32
        from PIL import Image
        rgb = lambda b: Image.fromarray(np.ascontiguousarray(b[:, :, ::-1]))
        out = self.model.predict({"narrow_old": rgb(narrow_old), "narrow_new": rgb(narrow_new), "wide_old": rgb(wide_old), "wide_new": rgb(wide_new)})["outputs"]
        return np.asarray(out, np.float32).reshape(-1)


def sample_frames(fps, total, event, n, fps_out=8):
    """Frame indices (ascending) of an 8 fps grid ending at the event frame (event clips) or at the last frame
    (normal clips, event=None); same arithmetic as fcw_student.decode_rgb (last, want)."""
    last = total - 1 if event is None else max(0, min(total - 1, int(round(event * fps))))
    want = sorted({int(round(last - k * fps / fps_out)) for k in range(n) if last - k * fps / fps_out >= 0})
    return last, want


def old_index(i, fps, lag=0.2):
    return max(0, int(round(i - lag * fps)))


def clip_features(path, event, n, net, size=224, with_rgb=False, warper=None):
    warper = warper or warp_pair
    """Features for one clip. Returns dict(idx, times, feat [N,1576] f16, rgb [N,224,224,3] u8 if with_rgb)."""
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    last, want = sample_frames(fps, total, event, n)
    need = sorted(set(want) | {old_index(i, fps) for i in want})
    keep, rgb = {}, {}
    cap.set(cv2.CAP_PROP_POS_FRAMES, need[0]); at = need[0]; needset, wantset = set(need), set(want)
    while at <= need[-1]:
        ok, bgr = cap.read()
        if not ok: break
        if at in needset: keep[at] = warper(bgr)
        if with_rgb and at in wantset: rgb[at] = cv2.cvtColor(cv2.resize(bgr, (size, size), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        at += 1
    cap.release()
    idx = [i for i in want if i in keep and old_index(i, fps) in keep]
    feat = np.stack([net(keep[old_index(i, fps)][0], keep[i][0], keep[old_index(i, fps)][1], keep[i][1]) for i in idx]).astype(np.float16)
    out = dict(idx=np.array(idx), times=np.array([(i - last) / fps for i in idx], np.float32), feat=feat, fps=fps, last=last)
    if with_rgb: out["rgb"] = np.stack([rgb[i] for i in idx])
    return out
