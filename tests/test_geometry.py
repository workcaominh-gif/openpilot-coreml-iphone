"""Synthetic checks (no model, no data): warp maps, YUV packing layout, projection, ribbon rules."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import numpy as np
from openpilot_coreml import geometry as g

W, H, F, HZ = 1164, 874, 910.0, 0.5

def test_maps_shape_and_centre():
    mx, my = g.warp_maps(g.NARROW, F, HZ, W, H)
    assert mx.shape == (256, 512) and my.shape == (256, 512)
    assert abs(mx[48, 256] - W / 2) < 1.0 and abs(my[48, 256] - H / 2) < 3.0

def test_yuv_pack_layout():
    img = np.zeros((256, 512, 3), np.uint8); img[:] = (30, 120, 200)
    p = g.pack_yuv(img)
    assert p.shape == (6, 128, 256) and p.dtype == np.uint8
    assert len({int(p[i].mean()) for i in range(4)}) == 1
    img[0::2, 0::2] = 255
    p = g.pack_yuv(img)
    assert p[0].mean() > p[1].mean() + 50 and p[0].mean() > p[3].mean() + 50

def test_project_straight_ahead():
    pts, ok = g.project([10, 20, 40], [0, 0, 0], [1.3, 1.3, 1.3], F, HZ, W, H)
    assert ok.all() and np.allclose(pts[:, 0], W / 2)
    assert pts[0, 1] > pts[1, 1] > pts[2, 1] > H / 2

def _dec(lead_x=None, lead_p=0.9):
    lanes = np.zeros((4, 33, 2)); lanes[0, :, 0] = -5.25; lanes[1, :, 0] = -1.75; lanes[2, :, 0] = 1.75; lanes[3, :, 0] = 5.25
    lead = np.array([lead_x or 0, 0.0, 10.0, 0.0])
    return dict(lanes=lanes, lead=lead, lead_p=lead_p if lead_x else 0.0, cam_height=1.3)

def test_ribbon_rules():
    assert g.ribbon_polygon(_dec(4.0), F, HZ, W, H) is None
    l, r, d = g.ribbon_polygon(_dec(25.0), F, HZ, W, H); assert d == 25.0
    assert abs(l[-1, 0] - r[-1, 0]) < 2
    l2, r2, d2 = g.ribbon_polygon(_dec(80.0), F, HZ, W, H); assert d2 == 80.0 and (r2[-1, 0] - l2[-1, 0]) > 0
    l3, r3, d3 = g.ribbon_polygon(_dec(None), F, HZ, W, H); assert d3 is None and l3.shape[0] > 10

def test_x_idxs():
    assert g.X_IDXS[0] == 0 and abs(g.X_IDXS[-1] - 192) < 1e-9 and abs(g.X_IDXS[16] - 48) < 1e-9
