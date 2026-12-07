"""Export comma.ai openpilot's driving vision model (v0.11.0 driving_vision.onnx, MIT, github.com/commaai/openpilot)
to Core ML for the app, and check it against the ONNX original on real frames of a test clip.

  python src/openpilot_coreml/export_coreml.py --onnx driving_vision.onnx --out OpenpilotVision.mlpackage [--precision fp16|fp32] [--check <clip.mp4>]

Inputs: four 512×256 RGB images — the narrow view (focal 910 px, principal point 256, 47.6) and the wide view
(focal 455 px, 256, 151.8), each now (`*_new`) and 0.2 s before (`*_old`), as the app warps them from the camera.
The model packs them itself the way openpilot's warp does (YUV420, BT.601 video range: 4 Y sub-images + U + V,
128×256 each), so the app does no per-pixel work on the CPU. Output `outputs` [1, 1576]: the vision slices (lane
lines, road edges, lead, pose, road transform, ...), offsets in the metadata `output_slices`.
"""
import sys
from pathlib import Path
import numpy as np, onnx, torch, coremltools as ct
from onnx2torch import convert
from onnx2torch.node_converters.registry import add_converter
from onnx2torch.utils.common import OperationConverterResult, OnnxMapping, onnx_mapping_from_node

opt = lambda k, d=None: sys.argv[sys.argv.index(k)+1] if k in sys.argv else d
SRC = Path(opt('--onnx', 'driving_vision.onnx'))
OUT = Path(opt('--out', 'release/OpenpilotVision.mlpackage'))
precision = opt('--precision', 'fp16')

# onnx2torch lacks a few of this model's newer op versions (opset 20): the uint8 Cast, tanh GELU, ReduceMean/ReduceL2
# with their axes given as a constant input, and Reshape 19.
class _Float(torch.nn.Module):
    def forward(self, x): return x.float()
class _Gelu(torch.nn.Module):
    def __init__(self, approximate): super().__init__(); self.approximate = approximate
    def forward(self, x): return torch.nn.functional.gelu(x, approximate=self.approximate)
class _Reduce(torch.nn.Module):
    def __init__(self, kind, axes, keep): super().__init__(); self.kind, self.axes, self.keep = kind, axes, keep
    def forward(self, x):
        if self.kind == 'mean': return x.mean(dim=self.axes, keepdim=self.keep)
        return torch.sqrt((x*x).sum(dim=self.axes, keepdim=self.keep))
class _Reshape(torch.nn.Module):
    def __init__(self, shape): super().__init__(); self.shape = shape
    def forward(self, x): return x.reshape(self.shape)
def _only_first(node): return OnnxMapping(inputs=(node.input_values[0],), outputs=node.output_values)
@add_converter(operation_type='Cast', version=19)
def _cast(node, graph): return OperationConverterResult(torch_module=_Float(), onnx_mapping=onnx_mapping_from_node(node))
@add_converter(operation_type='Gelu', version=20)
def _gelu(node, graph):
    a = node.attributes.get('approximate', 'none'); a = a.decode() if isinstance(a, bytes) else a
    return OperationConverterResult(torch_module=_Gelu(a), onnx_mapping=onnx_mapping_from_node(node))
def _reduce(kind):
    def convert_(node, graph):
        axes = tuple(int(v) for v in graph.initializers[node.input_values[1]].to_torch().flatten().tolist())
        return OperationConverterResult(torch_module=_Reduce(kind, axes, bool(node.attributes.get('keepdims', 1))), onnx_mapping=_only_first(node))
    return convert_
add_converter(operation_type='ReduceMean', version=18)(_reduce('mean'))
add_converter(operation_type='ReduceL2', version=18)(_reduce('l2'))
@add_converter(operation_type='Reshape', version=19)
def _reshape(node, graph): # A constant target shape (no zeros, so allowzero does not matter).
    shape = tuple(int(v) for v in graph.initializers[node.input_values[1]].to_torch().flatten().tolist())
    assert 0 not in shape, shape
    return OperationConverterResult(torch_module=_Reshape(shape), onnx_mapping=_only_first(node))

model = onnx.load(str(SRC))
net = convert(model).float().eval() # FP16 weights in the ONNX; float here, the precision is chosen at conversion.

def yuv_packed(rgb): # [1,3,256,512] RGB 0–255 -> [1,6,128,256] as openpilot's YUV420 input (BT.601 video range).
    r, g, b = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    y = 16+0.257*r+0.504*g+0.098*b
    u = torch.nn.functional.avg_pool2d((128-0.148*r-0.291*g+0.439*b)[:, None], 2)[:, 0]
    v = torch.nn.functional.avg_pool2d((128+0.439*r-0.368*g-0.071*b)[:, None], 2)[:, 0]
    return torch.stack([y[:, 0::2, 0::2], y[:, 0::2, 1::2], y[:, 1::2, 0::2], y[:, 1::2, 1::2], u, v], 1)
class Images(torch.nn.Module):
    def __init__(self, net): super().__init__(); self.net = net
    def forward(self, narrow_old, narrow_new, wide_old, wide_new):
        img = torch.cat([yuv_packed(narrow_old), yuv_packed(narrow_new)], 1)
        big = torch.cat([yuv_packed(wide_old), yuv_packed(wide_new)], 1)
        return self.net(img, big).float()
wrapped = Images(net).eval()
example = tuple(torch.rand(1, 3, 256, 512)*255 for _ in range(4))
traced = torch.jit.trace(wrapped, example)
NAMES = ['narrow_old', 'narrow_new', 'wide_old', 'wide_new']
mlmodel = ct.convert(traced, inputs=[ct.ImageType(name=n, shape=(1, 3, 256, 512), color_layout=ct.colorlayout.RGB, scale=1.0) for n in NAMES],
                     outputs=[ct.TensorType(name='outputs', dtype=np.float32)],
                     compute_precision=ct.precision.FLOAT16 if precision == 'fp16' else ct.precision.FLOAT32,
                     minimum_deployment_target=ct.target.iOS17, convert_to='mlprogram')
meta = dict((p.key, p.value) for p in model.metadata_props)
mlmodel.author = 'comma.ai (openpilot, MIT)'
mlmodel.short_description = f'openpilot v0.11.0 driving vision model, YUV packing built in (checkpoint {meta.get("model_checkpoint")}); {precision}'
mlmodel.user_defined_metadata['output_slices'] = meta['output_slices']
mlmodel.save(str(OUT))
print('saved', OUT)

if '--check' in sys.argv: # Real frames: the lead, lane lines and road edges against the ONNX model.
    import cv2, base64, pickle, onnxruntime as ort
    from PIL import Image
    cap = cv2.VideoCapture(opt('--check')); W, H = int(cap.get(3)), int(cap.get(4)); f, hz = 1501.0, 0.515
    th = np.arctan((hz*H-H/2)/f); c, s_ = np.cos(th), np.sin(th)
    def maps(fm, cxm, cym):
        u, v = np.meshgrid(np.arange(512.0), np.arange(256.0)); x, y = (u-cxm)/fm, (v-cym)/fm
        yy, zz = y*c+s_, -y*s_+c
        return (W/2+f*x/zz).astype(np.float32), (H/2+f*yy/zz).astype(np.float32)
    def pack(bgr, m): # (the ONNX input from OpenCV's YUV420, the warped picture for Core ML)
        warped = cv2.remap(bgr, m[0], m[1], cv2.INTER_LINEAR); yuv = cv2.cvtColor(warped, cv2.COLOR_BGR2YUV_I420)
        y = yuv[:256]; return np.stack([y[0::2, 0::2], y[0::2, 1::2], y[1::2, 0::2], y[1::2, 1::2], yuv[256:320].reshape(128, 256), yuv[320:384].reshape(128, 256)]), warped
    N, Wd = maps(910, 256, 47.6), maps(455, 256, 151.8)
    sl = pickle.loads(base64.b64decode(meta['output_slices']))
    sess = ort.InferenceSession(str(SRC), providers=['CPUExecutionProvider'])
    ml = ct.models.MLModel(str(OUT), compute_units=ct.ComputeUnit.ALL)
    rgb = lambda bgr: Image.fromarray(np.ascontiguousarray(bgr[:, :, ::-1]))
    def decode(o):
        n = lambda a: a[:a.size//2]
        lead = n(o[sl['lead']]).reshape(3, 6, 4); edges = n(o[sl['road_edges']]).reshape(2, 33, 2); lanes = n(o[sl['lane_lines']]).reshape(4, 33, 2)
        return lead[0, 0, 0], edges[:, 8, 0], lanes[:, 8, 0]
    for t in [5, 15, 30, 50.5]:
        frames = []
        for dt in (-0.2, 0):
            cap.set(cv2.CAP_PROP_POS_MSEC, (t+dt)*1000); ok, bgr = cap.read(); frames.append((pack(bgr, N), pack(bgr, Wd)))
        img = np.concatenate([frames[0][0][0], frames[1][0][0]])[None]; big = np.concatenate([frames[0][1][0], frames[1][1][0]])[None]
        a = sess.run(None, {'img': img, 'big_img': big})[0][0].astype(np.float32)
        b = ml.predict({'narrow_old': rgb(frames[0][0][1]), 'narrow_new': rgb(frames[1][0][1]), 'wide_old': rgb(frames[0][1][1]), 'wide_new': rgb(frames[1][1][1])})['outputs'][0]
        da, db = decode(a), decode(b)
        print(f't={t}: lane lines @12m onnx {np.round(da[2],2)} coreml {np.round(db[2],2)} | edges onnx {np.round(da[1],2)} coreml {np.round(db[1],2)} | lead {da[0]:.2f}/{db[0]:.2f}')
