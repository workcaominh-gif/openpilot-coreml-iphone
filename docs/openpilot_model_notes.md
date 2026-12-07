# comma.ai openpilot driving model (supercombo / driving_vision + driving_policy) as a perception engine for a single-camera iPhone app

Research date: 2026-10-04. Primary verification was done against a clone of `commaai/openpilot` master at commit `ec95db3f1fa19f76940497fedfdb62e09ea19912` (committed 2026-10-02), plus the `v0.11.0` tag's split ONNX files, both opened with the `onnx` Python package. Measurements marked "local measurement" were run on an Apple M1 Pro with onnxruntime 1.30.0 against those exact ONNX files, as part of this research.

Abbreviation used below: `REPO` = `https://github.com/commaai/openpilot/blob/ec95db3f1fa19f76940497fedfdb62e09ea19912`

---

## 1. Current architecture, files, input tensors and output tensors (units and frames)

### Takeaway
As of October 2026, the on-device ("small") driving model ships as **one combined ONNX, `openpilot/selfdrive/modeld/models/driving_supercombo.onnx`** (about 30.0M FP16 params, about 0.85 GMACs per frame). It is the v0.11.0 `driving_vision.onnx` (23.05M params) and `driving_policy.onnx` (6.95M params) fused, with the history queues moved inside the graph. It takes uint8 YUV420 frames from **two warped views** (narrow "img" and wide "big_img", each 512×256 packed as 6×128×256), plus desire, traffic convention and action-delay vectors. It returns one 2576-float vector: 4 lane lines and 2 road edges (y,z at 33 fixed distances, 0–192 m), **one lead object** (x,y,v,a over 0–10 s, given at 3 "lead at time t+0/2/4 s" offsets with probabilities), an ego plan (33 points over 0–10 s), ego pose (velocity and rotation rate), camera height and roll/pitch/yaw cues, plus meta and desire probabilities. Everything is in metres, m/s, m/s² and radians in the calibrated device frame: **x forward, y right, z down, origin at the camera**.

### Cited Findings

**File history and names**
- Feb 2025: the single `supercombo` was split into vision and policy networks: "modeld refactor: supercombo -> vision+policy (#34718)", 2025-02-28 — [commit 29ca4aa7de / PR #34718](https://github.com/commaai/openpilot/pull/34718)
- At tag v0.11.0 (released 2026-03-17) the models folder held `driving_vision.onnx`, `driving_policy.onnx`, `big_driving_vision.onnx`, `big_driving_policy.onnx` and `dmonitoring_model.onnx`, all as Git LFS pointers — [v0.11.0 models dir](https://github.com/commaai/openpilot/tree/v0.11.0/selfdrive/modeld/models)
- 2026-06-13: "modeld: run the driving model as a single combined onnx (#38173)" — [PR #38173](https://github.com/commaai/openpilot/pull/38173)
- 2026-06-22: the repo root directories moved into a nested `openpilot/` dir (#38219), so paths are now `openpilot/selfdrive/modeld/...` — [PR #38219](https://github.com/commaai/openpilot/pull/38219)
- 2026-09-15: "modeld: move history queues into ONNX (#38916)" — [PR #38916](https://github.com/commaai/openpilot/pull/38916)
- Current models dir: `driving_supercombo.onnx` (60.9 MB), `dmonitoring_model.onnx`, `big_driving_tinygrad.pkl` (773 MB, the "chestnut" big model, shipped only as a compiled tinygrad pickle), and warp pickles for 1344×760 and 1928×1208 cameras — [REPO/openpilot/selfdrive/modeld/models](https://github.com/commaai/openpilot/tree/ec95db3f1fa19f76940497fedfdb62e09ea19912/openpilot/selfdrive/modeld/models); `.onnx` files are LFS-tracked per [REPO/.gitattributes](https://github.com/commaai/openpilot/blob/ec95db3f1fa19f76940497fedfdb62e09ea19912/.gitattributes)
- The SConscript compiles `driving_supercombo.onnx` into `driving_tinygrad.pkl` with tinygrad's `compile_onnx.py`. It also compiles a separate warp kernel per camera resolution (`compile_warp.py --warp-to 512x256 --layout yuv420 --frames 2`) — [REPO/openpilot/selfdrive/modeld/SConscript](https://github.com/commaai/openpilot/blob/ec95db3f1fa19f76940497fedfdb62e09ea19912/openpilot/selfdrive/modeld/SConscript)
- The combined ONNX metadata `model_checkpoint` is `6a7d09ad-…/200/a27b3122-…/100`. That is the same vision checkpoint (`6a7d09ad-…/200`) and policy checkpoint (`a27b3122-…/100`) as in v0.11.0's split files, so the current small model is the v0.11.0 network repackaged (local measurement: `onnx` metadata_props of [driving_supercombo.onnx](https://github.com/commaai/openpilot/blob/ec95db3f1fa19f76940497fedfdb62e09ea19912/openpilot/selfdrive/modeld/models/driving_supercombo.onnx), [v0.11.0 driving_vision.onnx](https://github.com/commaai/openpilot/blob/v0.11.0/selfdrive/modeld/models/driving_vision.onnx), [v0.11.0 driving_policy.onnx](https://github.com/commaai/openpilot/blob/v0.11.0/selfdrive/modeld/models/driving_policy.onnx))

**Combined model I/O (current master), from the ONNX graph**

Local measurement: inspecting [driving_supercombo.onnx](https://github.com/commaai/openpilot/blob/ec95db3f1fa19f76940497fedfdb62e09ea19912/openpilot/selfdrive/modeld/models/driving_supercombo.onnx) shows producer PyTorch 2.13.0, opset 20, 30,003,340 params, FP16 initializers.

| Input | Shape / dtype | Meaning |
|---|---|---|
| `new_img` | [2, 6, 128, 256] uint8 | The newest warped frame for each of the two views (index 0 = `img`, the narrow/road view; index 1 = `big_img`, the wide view). Each is a 256×512 YUV420 image packed into 6 channels |
| `desire` | [8] float32 | One-hot desire *pulse* (lane change etc.) |
| `traffic_convention` | [1, 2] float32 | One-hot: index 0 = left-hand-drive car (right-hand traffic), index 1 = right-hand-drive |
| `action_t` | [1, 2] float32 | [lateral, longitudinal] actuation delay in seconds |
| `state_img_q` | [2, 5, 6, 128, 256] uint8 | Recurrent: the last 5 frames per view (fed back from `next_state_img_q`) |
| `state_desire_q` | [100, 1, 8] float32 | Recurrent desire history |
| `state_feat_q` | [96, 1, 512] float32 | Recurrent 512-d vision feature history |

| Output | Shape |
|---|---|
| `outputs` | [1, 2576] float32 |
| `next_state_img_q`, `next_state_desire_q`, `next_state_feat_q` | Same shapes as the state inputs |

- How modeld fills these inputs: `traffic_convention[int(is_rhd)] = 1`; desire is fed as a rising-edge pulse; `action_t = [lat_delay + frame_delay + action_delay, long_delay + …]` — [REPO/openpilot/selfdrive/modeld/modeld.py](https://github.com/commaai/openpilot/blob/ec95db3f1fa19f76940497fedfdb62e09ea19912/openpilot/selfdrive/modeld/modeld.py)

**Output slices of the 2576-float vector** (from the ONNX `output_slices` metadata), followed by the decoding in [REPO/openpilot/selfdrive/modeld/parse_model_outputs.py](https://github.com/commaai/openpilot/blob/ec95db3f1fa19f76940497fedfdb62e09ea19912/openpilot/selfdrive/modeld/parse_model_outputs.py) and the constants in [REPO/openpilot/selfdrive/modeld/constants.py](https://github.com/commaai/openpilot/blob/ec95db3f1fa19f76940497fedfdb62e09ea19912/openpilot/selfdrive/modeld/constants.py):

| Slice | Range (size) | Decoded shape and meaning |
|---|---|---|
| `meta` | 0–55 (55) | Sigmoid probabilities: engaged; gas/brake disengage, steer override, hard brake 3/4/5 m/s² in the next 2/4/6/8/10 s; gas/brake press and blinkers |
| `desire_pred` | 55–87 (32) | Softmax over 4×8 desires |
| `pose` | 87–99 (12) | MDN, 6 means + 6 log-stds: trans (x,y,z) and rot (r,p,y) |
| `wide_from_device_euler` | 99–105 (6) | 3 + 3: rotation between the wide and narrow cameras |
| `road_transform` | 105–117 (12) | 6 + 6: `roadTransformTrans[2]` is used as the camera height |
| `lane_lines` | 117–645 (528) | 4 lines × 33 points × (y,z) × (mean, std) |
| `lane_lines_prob` | 645–653 (8) | Sigmoid; modeld publishes `[1::2]`, i.e. 4 probabilities |
| `road_edges` | 653–917 (264) | 2 edges × 33 × (y,z) × (mean, std) |
| `lead` | 917–1061 (144) | 3 × 6 × 4 × (mean, std) |
| `lead_prob` | 1061–1064 (3) | Sigmoid |
| `hidden_state` | 1064–1576 (512) | Vision feature vector |
| `plan` | 1576–2566 (990) | 33 × 15 × (mean, std) |
| `desire_state` | 2566–2574 (8) | Softmax |

- **MDN decoding:** the first half of each block is the mean and the second half is the log of the std, so `std = exp(clip(x, ≤11))`. Lead and plan are parsed as multi-hypothesis only when the raw width differs from `2×shape`. For the current lead (144 = 2×3×6×4) and plan (990 = 2×33×15), they are **not** multi-hypothesis — [parse_model_outputs.py](https://github.com/commaai/openpilot/blob/ec95db3f1fa19f76940497fedfdb62e09ea19912/openpilot/selfdrive/modeld/parse_model_outputs.py)
- **Sampling grids:** `X_IDXS[i] = 192·(i/32)²` m for i = 0..32 (0, 3, 12, 27, 48, 75, 108, 147, 192 m at every 4th index). `T_IDXS[i] = 10·(i/32)²` s. `LEAD_T_IDXS = [0,2,4,6,8,10]` s. `LEAD_T_OFFSETS = [0,2,4]` s. `NUM_LANE_LINES = 4`, `NUM_ROAD_EDGES = 2`. Plan columns are POSITION 0:3, VELOCITY 3:6, ACCELERATION 6:9, T_FROM_CURRENT_EULER 9:12, ORIENTATION_RATE 12:15 — [constants.py](https://github.com/commaai/openpilot/blob/ec95db3f1fa19f76940497fedfdb62e09ea19912/openpilot/selfdrive/modeld/constants.py)
- **Lane lines and road edges** are published with x = `X_IDXS` (metres ahead), y = column 0 and z = column 1. One std per line is published (`lane_lines_stds[0,:,0,0]`). **Leads** are published as `leadsV3[i]` for i = 0..2, each with `t = [0,2,4,6,8,10]`, arrays x, y, v, a and their stds, `prob = lead_prob[i]` and `probTime = LEAD_T_OFFSETS[i]` — [REPO/openpilot/selfdrive/modeld/fill_model_msg.py](https://github.com/commaai/openpilot/blob/ec95db3f1fa19f76940497fedfdb62e09ea19912/openpilot/selfdrive/modeld/fill_model_msg.py)
- The cereal schema documents `LeadDataV3.prob` as "probability that car is your lead at time t" — [REPO/openpilot/cereal/log.capnp](https://github.com/commaai/openpilot/blob/ec95db3f1fa19f76940497fedfdb62e09ea19912/openpilot/cereal/log.capnp)
- **Units and frame.** All frame and unit evidence below is in [REPO/openpilot/selfdrive/controls/radard.py](https://github.com/commaai/openpilot/blob/ec95db3f1fa19f76940497fedfdb62e09ea19912/openpilot/selfdrive/controls/radard.py) unless noted:
  - Lead `v` is the lead's absolute speed: `vRel = lead.v[0] - model_v_ego`.
  - Distance is measured from the camera: `dRel = lead.x[0] - RADAR_TO_CAMERA` with `RADAR_TO_CAMERA = 1.52` ("RADAR is ~ 1.5m ahead from center of mesh frame").
  - y is positive to the right: radar's `yRel = -lead.y[0]`.
  - Lane-departure logic confirms y-right: the left line is "close" when `lane_lines[1].y[0] > -(1.08 + CAMERA_OFFSET)` — [REPO/openpilot/selfdrive/controls/lib/ldw.py](https://github.com/commaai/openpilot/blob/ec95db3f1fa19f76940497fedfdb62e09ea19912/openpilot/selfdrive/controls/lib/ldw.py)
  - The device/calibrated frame is "x->forward, y->right, z->down" — [REPO/openpilot/common/transformations/camera.py](https://github.com/commaai/openpilot/blob/ec95db3f1fa19f76940497fedfdb62e09ea19912/openpilot/common/transformations/camera.py)
- **Ego motion from vision.** `cameraOdometry.trans` comes from `pose[:3]` and is a velocity in m/s: calibrationd treats `trans[0] > 15 mph` as "fast". `roadTransformTrans[2]` gives the camera height. The default height is `HEIGHT_INIT = 1.22` m — [REPO/openpilot/selfdrive/locationd/calibrationd.py](https://github.com/commaai/openpilot/blob/ec95db3f1fa19f76940497fedfdb62e09ea19912/openpilot/selfdrive/locationd/calibrationd.py); [fill_model_msg.py](https://github.com/commaai/openpilot/blob/ec95db3f1fa19f76940497fedfdb62e09ea19912/openpilot/selfdrive/modeld/fill_model_msg.py)
- radard uses `model_v_ego = modelV2.velocity.x[0]`, which is the model's own vision-estimated ego speed — [radard.py](https://github.com/commaai/openpilot/blob/ec95db3f1fa19f76940497fedfdb62e09ea19912/openpilot/selfdrive/controls/radard.py)

**Split v0.11.0 model I/O, for reference** (local measurement on the v0.11.0 ONNX files)
- `driving_vision.onnx`:
  - Inputs `img` [1,12,128,256] uint8 and `big_img` [1,12,128,256] uint8 (12 = 2 frames × 6 channels).
  - Output `outputs` [1,1576] FP16 with the same vision slices as above, ending with `hidden_state` 512.
  - 23,053,794 params; ops include 60 Conv (29 of them depthwise), 66 Gemm, 19 Gelu.
  - Source: [v0.11.0 driving_vision.onnx](https://github.com/commaai/openpilot/blob/v0.11.0/selfdrive/modeld/models/driving_vision.onnx)
- `driving_policy.onnx`:
  - Inputs `desire_pulse` [1,25,8] FP16, `traffic_convention` [1,2] FP16, `features_buffer` [1,25,512] FP16.
  - Output [1,1000] = plan 990 + desire_state 8 + pad 2.
  - 6,949,521 params; transformer-style ops (MatMul, LayerNormalization, Softmax).
  - Source: [v0.11.0 driving_policy.onnx](https://github.com/commaai/openpilot/blob/v0.11.0/selfdrive/modeld/models/driving_policy.onnx)
- The v0.11.0 models README describes the inputs:
  - Image streams: "Two consecutive images (256 * 512 * 3 in RGB) recorded at 20 Hz : 393216 = 2 * 6 * 128 * 256".
  - "Channels 0,1,2,3 represent the full-res Y channel … Y[::2, ::2], Y[::2, 1::2], Y[1::2, ::2], and Y[1::2, 1::2]; Channel 4 … U; Channel 5 … V". The same layout applies to a "wide image stream".
  - Policy inputs: desire, traffic convention ("right-hand or left-hand traffic : 2"), and a "feature buffer … 5 seconds temporal context".
  - Source: [v0.11.0 models/README.md](https://github.com/commaai/openpilot/blob/v0.11.0/selfdrive/modeld/models/README.md)
- **Temporal sampling.** v0.11.0 modeld keeps an image queue of `6*(MODEL_RUN_FREQ//MODEL_CONTEXT_FREQ + 1)` channels, i.e. 5 frames at 20 Hz. It feeds the model the first and last of them via `np.linspace(0, …, n_frames_input)`, so the two frames are **0.2 s apart**. Features and desire are subsampled every 4th 20 Hz step, giving 25 entries, i.e. 5 s at 5 Hz (`MODEL_RUN_FREQ = 20`, `MODEL_CONTEXT_FREQ = 5 # "model_trained_fps"`) — [v0.11.0 modeld.py](https://github.com/commaai/openpilot/blob/v0.11.0/selfdrive/modeld/modeld.py); [constants.py](https://github.com/commaai/openpilot/blob/ec95db3f1fa19f76940497fedfdb62e09ea19912/openpilot/selfdrive/modeld/constants.py)

**Architecture and training (published description)**
- comma's CVPR 2025 workshop paper describes the driving stack:
  - "a supervised feature extractor based on the FastViT architecture" taking 128×256 images "from two cameras: wide and narrow field of view".
  - The extractor is trained on "lane lines, road edges, lead car information, and ego car future trajectory".
  - "a small Transformer based temporal model" is the policy.
  - "lane lines and road edges outputs are used for visualization, and never used as part of a steering policy".
  - Training used 400k one-minute segments at 5 Hz.
  - Source: [Learning to Drive from a World Model, arXiv 2504.19077](https://arxiv.org/html/2504.19077v1)
- Release history of the model:
  - v0.10.0 (2025-08-05): World Model training architecture; the longitudinal MPC was replaced by end-to-end planning.
  - v0.10.1: "Driving Vision Model: trained on 4x the number of segments".
  - v0.10.3: "New temporal policy architecture".
  - v0.11.0 (2026-03-17): "Fully trained using a learned simulator".
  - v0.11.2 (2026-08-12): "Big model with 880M parameters" and "Support for big models running on an external GPU".
  - Source: [REPO/RELEASES.md](https://github.com/commaai/openpilot/blob/ec95db3f1fa19f76940497fedfdb62e09ea19912/RELEASES.md)
- The chestnut blog post describes chestnut as an AMD Radeon RX 9060 8GB eGPU for the comma four. It says the big model has "1 billion parameters", "30x more parameters, 100x more FLOPs" than the on-device model. This conflicts with the "880M" figure in RELEASES.md — [comma blog: Introducing chestnut](https://blog.comma.ai/chestnut/); [RELEASES.md](https://github.com/commaai/openpilot/blob/ec95db3f1fa19f76940497fedfdb62e09ea19912/RELEASES.md)
- A 2026 comma blog post mentions a "ConvNeXt FP16 Overflow" bug ("Some inputs push the residual past FP16's 65,504 limit leading to inf") in a vision encoder. This suggests at least some 2026 encoders are ConvNeXt-style rather than FastViT — [comma blog: Bugs that broke driving: ML edition](https://blog.comma.ai/ml-bugs/)

### Inferences
- The model gives exactly **one in-path "lead" concept**, not a list of vehicles. The 3 `leadsV3` entries are "who is my lead at t+0 s / t+2 s / t+4 s" hypotheses, each with a 0–10 s future trajectory. radard uses entry 0 as `leadOne` and entry 1 as `leadTwo`.
- The model has **no ego-speed or CAN input**. Its inputs are images, desire, traffic convention and action delay, and it estimates ego speed (`plan` velocity, `pose` trans) from vision. That suits a dashcam or iPhone with no vehicle bus.
- For Vietnam (right-hand traffic, left-hand-drive cars), `traffic_convention = [1, 0]`, which is the default comma fleet case.
- The architecture field in the paper (FastViT) may be out of date for the shipped 2026 weights. The ONNX op profile (depthwise convs + Gemm + GELU, no attention in the vision part) fits either a FastViT- or a ConvNeXt-like conv backbone.

### Gaps
- comma does not document which backbone the exact shipped v0.11.x weights use. The paper says FastViT (Apr 2025); the 2026 blog mentions ConvNeXt.
- The internal input layout of the big (chestnut) model was not verified. Its ONNX is not in master, only a compiled tinygrad pickle. `common/transformations/model.py` defines a `BIGMODEL_INPUT_SIZE = (1024, 512)` frame, but I could not confirm the big model uses it.
- The exact meaning of every `meta` index beyond the slices in `constants.py`, and the exact semantics of `road_transform` rotation components, were not verified.

---

## 2. Camera calibration and warp requirements; using non-comma cameras

### Takeaway
The model never sees raw camera pixels. Each frame is **homography-warped into a fixed virtual pinhole camera**:
- **Narrow view:** 512×256, focal length 910 px, principal point (256, 47.6), so about 31.4° horizontal FOV with the horizon about 48 px from the top.
- **Wide view:** 512×256, focal length 455 px, principal point (256, 151.8), so about 58.7° horizontal FOV.

The warp is `K_cam · view_from_device · R(roll, pitch, yaw) · K_model⁻¹`. It needs only the camera intrinsics (a single focal length and the image centre in comma's code) and the device-to-road rotation. Height is not part of the warp; the model estimates height itself. A different camera (iPhone, unknown-FOV dashcam) is supported in principle by substituting its intrinsics. modeld already has a single-camera path where both views are warped from one camera. Community ports (flowpilot on Android phones, 1280×720 default with optional chessboard intrinsics) have done exactly this. Lens distortion is not modelled.

### Cited Findings
- **Model frames**, defined in [REPO/openpilot/common/transformations/model.py](https://github.com/commaai/openpilot/blob/ec95db3f1fa19f76940497fedfdb62e09ea19912/openpilot/common/transformations/model.py):
  - `MEDMODEL_INPUT_SIZE = (512, 256)`, `MEDMODEL_CY = 47.6`, `medmodel_fl = 910.0`, with intrinsics `[[910, 0, 256], [0, 910, 47.6], [0, 0, 1]]`.
  - `SBIGMODEL_INPUT_SIZE = (512, 256)`, `sbigmodel_fl = 455.0`, `cy = 0.5*(256+47.6)`.
  - `get_warp_matrix(device_from_calib_euler, intrinsics, bigmodel_frame)` returns `intrinsics @ view_frame_from_device_frame @ rot_from_euler(rpy) @ calib_from_model`.
- modeld uses the medmodel frame (fl 910) for the main/narrow camera (`get_warp_matrix(..., main_intrinsics, False)`) and the sbigmodel frame (fl 455) for the wide camera (`..., True`). The rpy comes from `extrinsicsCalibration.rpyCalib` — [modeld.py](https://github.com/commaai/openpilot/blob/ec95db3f1fa19f76940497fedfdb62e09ea19912/openpilot/selfdrive/modeld/modeld.py)
- **Single-camera path.** If no narrow stream exists, modeld uses the wide camera as main (`main_wide_camera = VISION_STREAM_NARROW_ROAD not in available_streams`) and sets `buf_extra = buf_main`. Both model views are then warped from the same camera with different intrinsics targets — [modeld.py](https://github.com/commaai/openpilot/blob/ec95db3f1fa19f76940497fedfdb62e09ea19912/openpilot/selfdrive/modeld/modeld.py)
- **comma camera intrinsics.** comma intrinsics are a single focal length with the principal point at the image centre:
  - comma 3/3X narrow: `CameraConfig(1928, 1208, 2648.0)`.
  - Wide fisheye: `_ar_ox_fisheye = CameraConfig(1928, 1208, 567.0)`, with the code comment "focal length probably wrong? magnification is not consistent across frame".
  - OS04C10 (newer): narrow `CameraConfig(1344, 760, 1522*3/4)`, wide fl `567/4*3`.
  - Legacy EON: `CameraConfig(1164, 874, 910.0)`.
  - Source: [REPO/openpilot/common/transformations/camera.py](https://github.com/commaai/openpilot/blob/ec95db3f1fa19f76940497fedfdb62e09ea19912/openpilot/common/transformations/camera.py)
- **Online extrinsic calibration (calibrationd)**, from [calibrationd.py](https://github.com/commaai/openpilot/blob/ec95db3f1fa19f76940497fedfdb62e09ea19912/openpilot/selfdrive/locationd/calibrationd.py):
  - It estimates roll/pitch/yaw from the model's own `cameraOdometry`. Pitch is `-atan2(trans_z, trans_x)` and yaw is `atan2(trans_y, trans_x)` of the predicted ego translation.
  - It only updates when "straight_and_fast": v > 15 mph and |yaw rate| < 2°/s.
  - It takes height from `roadTransformTrans[2]` (default 1.22 m).
  - It needs `INPUTS_NEEDED = 5` blocks of `BLOCK_SIZE = 100` frames.
  - Validity limits: `YAW_LIMITS = ±0.0691 rad` (≈ ±3.96°) and `PITCH_LIMITS = [-0.0907, 0.17]` rad (≈ −5.2° to +9.7°). The mici device allows a wider range.
  - A code comment explains the gradual updates: "Abrupt transitions are not good for feedback loop through supercombo model."
- comma's blog describes calibration as warping input "into the calibrated frame, which is aligned with the pitch and yaw of the vehicle. This normalizes the image stream to account for the various ways in which people mount their devices" — [How openpilot works in 2021](https://blog.comma.ai/openpilot-in-2021/)
- **flowpilot (Android phones / PCs)**:
  - It is described as an "openpilot based driver assistance system that runs on linux, windows and android powered machines" and is GPL-3.0 licensed (last push 2024-09) — [flowdriveai/flowpilot](https://github.com/flowdriveai/flowpilot)
  - It ships older `supercombo.onnx`/`.dlc` models (`selfdrive/assets/models/f2`, `f3`) and an `SNPEModelRunner` — [flowpilot repo tree](https://github.com/flowdriveai/flowpilot)
  - Its camera default is `frameSize = {1280, 720}` with `f_focal_length = 910.0f`, overridable by a stored `"CameraMatrix"` param — [flowpilot Camera.java](https://github.com/flowdriveai/flowpilot/blob/master/common/java/ai.flow.common/transformations/Camera.java)
  - It includes a chessboard intrinsic calibrator (`Calib3d.findChessboardCorners`) — [flowpilot CameraCalibratorIntrinsic.java](https://github.com/flowdriveai/flowpilot/blob/master/selfdrive/calibration/java/ai.flow.calibration/CameraCalibratorIntrinsic.java)
  - Phone camera access was done by rewriting camerad on Android APIs while leaving core openpilot logic unchanged — [How flowpilot works](https://flowdrive.substack.com/p/how-flowpilot-works)
- The OP-Deepdive re-implementation (2022) describes the same principle. It applies an "image warping operation, to make the images look like the ones taken from a standard camera" (a "virtual camera") and then resizes to 128×256 — [Level 2 Autonomous Driving on a Single Device: Diving into the Devils of Openpilot, arXiv 2206.08176](https://ar5iv.labs.arxiv.org/html/2206.08176)
- A community project uses comma's pretrained supercombo ONNX on arbitrary video to predict lane lines. Its README gives no preprocessing details — [MTammvee/openpilot-supercombo-model](https://github.com/MTammvee/openpilot-supercombo-model)

### Inferences
- **FOV arithmetic** (from the intrinsics above):
  - Narrow view: HFOV = 2·atan(256/910) ≈ 31.4°, vertically about +3.0° above to −12.9° below the horizon.
  - Wide view: HFOV = 2·atan(256/455) ≈ 58.7°, about +18.5° to −12.9°.
  - An iPhone 1× wide camera in landscape covers both views. The narrow view is a centre crop at roughly 1.5× downsampling from 1920-px-wide video.
  - A dashcam with a 100–140° fisheye covers both, but needs undistortion first. comma's warp is a pure homography: no distortion model appears in `get_warp_matrix`.
- **Recipe for our app:**
  1. Get K. On iPhone, the AVFoundation per-frame intrinsic-matrix delivery or a one-time chessboard calibration (as flowpilot does). For an unknown RTSP dashcam, a chessboard or a vanishing-point/FOV estimate. `camera.py` also has `get_calib_from_vp(vp, intrinsics)`.
  2. Estimate pitch/yaw from the vanishing point or by copying calibrationd's loop: feed an initial guess, read `pose`, and average while driving straight above 15 mph. Roll is mostly 0.
  3. Build `M = K_cam · view_from_device · R(rpy) · K_model⁻¹` for each view.
  4. Warp to 512×256 (Metal / vImage / Core Image).
  5. Convert to YUV420 and pack 4 Y-subsamples + U + V into a 6×128×256 uint8 tensor.
- **Domain-shift risks:**
  - The wide view was trained on comma's fisheye lens, warped by homography with the distortion left in.
  - comma's ISP colour/tone, and its mounting height (default 1.22 m; iPhone and dashcam mounts may differ).
  - These will bias distances unless validated.
- The model expects 20 Hz input with two frames 0.2 s apart and a 5 s feature history at 5 Hz. Running at 15 fps without resampling would mis-scale the motion cues behind velocity and pose outputs. Feed 20 Hz, or reconstruct frames at the right time spacing.

### Gaps
- I found no published, quantified evaluation of the current (v0.10–v0.11) model on non-comma cameras (iPhone or dashcam). flowpilot's actual on-road lead and lane accuracy with phone cameras is undocumented in the sources I reached.
- I could not confirm whether comma's training applies augmentation over focal length or distortion (which would make it robust to foreign intrinsics). The paper and blogs don't say.
- Whether current models still need comma's fisheye distortion in the wide view to perform well is unknown.

---

## 3. Accuracy evidence (lead distance and velocity vs radar; lanes and edges; dense traffic; motorcycles; how leads are trained)

### Takeaway
comma has **not published quantitative lead-distance or lead-speed accuracy** for its vision model. The best hard data found:
- A Sept 2026 community PR (on the v0.11.2 model, Toyota RAV4 with a Continental ARS510 radar) found vision lead *speed* "roughly 2× noisier" than radar: median 1.1–2.0 vs 0.6–1.2 m/s at 20–120 m. Radar "reacts earlier than vision-only to real slowdowns".
- openpilot's own vision-to-radar matching tolerates a range disagreement of max(25 % of distance, 5 m).
- Older academic re-evaluation (OP-Deepdive, 2021-era supercombo) shows trajectory errors growing steeply with distance and with foreign cameras/datasets.

There is no evidence on motorcycles or dense Asian traffic.

### Cited Findings
- **Community fusion PR #39021** (closed draft, 2026-09-27), run as open-loop replay on 0.11.2 with a Toyota RAV4 2023 and its Continental ARS510 radar — [commaai/openpilot PR #39021](https://github.com/commaai/openpilot/pull/39021):
  - "Refereed by the radar's own 4 s range slope, vision speed is roughly 2× noisier than this radar's (median 1.1–2.0 vs 0.6–1.2 m/s at 20–120 m). Vision's vStd tracks that only loosely."
  - "Radar still reacts earlier than vision-only to real slowdowns."
  - The authors also noted that in sustained false-closing radar episodes "range sided with vision in 22 of 33 cases".
- **openpilot's radar/vision lead matching** (Laplacian likelihood on d, y, v with the model's stds). From [radard.py](https://github.com/commaai/openpilot/blob/ec95db3f1fa19f76940497fedfdb62e09ea19912/openpilot/selfdrive/controls/radard.py):
  - Distance sanity is `abs(track.dRel - offset_vision_dist) < max(offset_vision_dist*.25, 5.0)`.
  - The vision lead is used directly when there is no matched radar track and `lead_prob > .5`, with `aLeadTau = 0.3`.
  - A low-speed override prefers close radar tracks below 25 m.
- **Lead training data** is not fully described publicly. The v0.10 release post says they adjusted "lead data filtering logic for stop and go situations", decreasing "ignored low speed frames from 78% to 52% for the lead output training", validated in "25 CARLA simulator scenarios" — [openpilot 0.10 blog](https://blog.comma.ai/010release/)
- v0.8.10 (2021) fixed a lead multi-hypothesis selection bug: a weighting problem in picking the best hypothesis. The fix "dramatically improved cut-in prediction" — [openpilot 0.8.10 blog](https://blog.comma.ai/0810release/). The current model no longer outputs lead hypotheses (see Q1).
- **OP-Deepdive** (2022, evaluating the then-current original supercombo; these are ego-trajectory errors, not lead-distance errors), per the paper's tables as extracted — [arXiv 2206.08176](https://ar5iv.labs.arxiv.org/html/2206.08176):
  - nuScenes: 1.96 m (0–10 m range) and 11.36 m (30–50 m).
  - comma2k19: 0.44 m (0–10 m) and 3.43 m (30–50 m).
  - The authors attribute part of the gap to dataset mismatch (frame rate and camera). They also report the model "fails to detect the leading vehicle at night" in their tests.
- openpilot's official limitations list includes:
  - "When driving on roads with pedestrians, cyclists, etc."
  - "In presence of vehicles in the same lane that are not moving."
  - "When surrounding vehicles perform close cut-ins from neighbor lanes."
  - Source: [REPO/docs/LIMITATIONS.md](https://github.com/commaai/openpilot/blob/ec95db3f1fa19f76940497fedfdb62e09ea19912/docs/LIMITATIONS.md)
- Lane lines and road edges are trained as auxiliary outputs, "used for visualization, and never used as part of a steering policy" — [arXiv 2504.19077](https://arxiv.org/html/2504.19077v1)
- The model publishes per-output uncertainty: `lead.xStd/yStd/vStd/aStd`, `laneLineStds`, `roadEdgeStds`, and `position.xStd…` for the plan — [fill_model_msg.py](https://github.com/commaai/openpilot/blob/ec95db3f1fa19f76940497fedfdb62e09ea19912/openpilot/selfdrive/modeld/fill_model_msg.py)

### Inferences
- Without official numbers, a reasonable working assumption is that vision lead range error grows with distance (radard's 25 % gate is a design hint, not a measurement). Lead speed noise is about 1–2 m/s at 20–120 m on comma hardware. Expect worse on a foreign camera until validated against our own ground truth: the tape-measure clips or LiDAR-equipped iPhone recordings in our replay workflow.
- Because there is only one lead output, accuracy for *all other* vehicles is undefined: the model simply does not report them.

### Gaps
- No primary comma source states the lead label source explicitly. Radar-derived fleet labels are widely assumed, and one search-engine summary claimed it, but I could not find it on a comma page, so it is unverified.
- No published lead-distance error vs radar or LiDAR for any model version.
- No quantitative lane-line or road-edge accuracy.
- No evidence (positive or negative) on motorcycles, scooters, dense mixed traffic, or Vietnam/SE-Asia roads. The training-data geography is not disclosed in the paper.

---

## 4. Licence

### Takeaway
The repository, **including the ONNX weights committed in it**, is under a single MIT licence (Copyright 2018 Comma.ai). I found no separate model or weights licence. The README adds an indemnification clause and "research purposes only / not a product" disclaimers. flowpilot (a possible source of phone-port code) is **GPL-3.0**, not MIT.

### Cited Findings
- The root `LICENSE` is the standard MIT text, "Copyright (c) 2018, Comma.ai, Inc.". It is the only LICENSE/COPYING file in `git ls-files` — [REPO/LICENSE](https://github.com/commaai/openpilot/blob/ec95db3f1fa19f76940497fedfdb62e09ea19912/LICENSE)
- The README says:
  - "openpilot is released under the MIT license. Some parts of the software are released under other licenses as specified."
  - "Any user of this software shall indemnify and hold harmless Comma.ai, Inc. … from and against all allegations, claims …"
  - "THIS IS ALPHA QUALITY SOFTWARE FOR RESEARCH PURPOSES ONLY. THIS IS NOT A PRODUCT."
  - Source: [REPO/README.md](https://github.com/commaai/openpilot/blob/ec95db3f1fa19f76940497fedfdb62e09ea19912/README.md)
- The model files are stored in the same repo (Git LFS for `*.onnx` and `big_*_tinygrad.pkl`) with no model-specific licence file in `openpilot/selfdrive/modeld/` — [REPO/.gitattributes](https://github.com/commaai/openpilot/blob/ec95db3f1fa19f76940497fedfdb62e09ea19912/.gitattributes); [models dir](https://github.com/commaai/openpilot/tree/ec95db3f1fa19f76940497fedfdb62e09ea19912/openpilot/selfdrive/modeld/models)
- flowpilot's licence is GPL-3.0 — [flowdriveai/flowpilot](https://github.com/flowdriveai/flowpilot)

### Inferences
- Shipping the ONNX weights inside a commercial iOS app appears allowed under MIT, provided the copyright and permission notice is included. The README's indemnification clause sits outside the LICENSE text, and its enforceability is a legal question. Avoid copying flowpilot code, or accept GPL-3.0 for those parts.

### Gaps
- No explicit comma statement found that "the MIT licence covers the trained weights", and no statement of training-data terms. A legal review is advisable before an App Store release.

---

## 5. On-device runtime and the iPhone path (ONNX → Core ML, ≥15 fps)

### Takeaway
The small model is cheap: about 30M params and about 0.85 GMACs per frame. In local tests on an M1 Pro with ONNX Runtime:
- CPU EP: 13.6 ms (vision) / 17.0 ms (combined).
- CoreML EP in **MLProgram** format: 3.0 ms (all compute units) and 1.8 ms (CPU+Neural Engine). In that format Core ML takes 245/251 nodes.
- CoreML EP in the default NeuralNetwork format: **0 nodes**, so it silently runs on CPU.

A community project ("Jetlink for iPhone", Sept 2026) already ran openpilot's **~1B-param big model** on an iPhone 17 Pro Neural Engine via onnxruntime + CoreML at 17.7 ms mean (21.5 ms p99) per frame. So the small model at 20 fps on recent iPhones is clearly feasible. The real pitfalls are FP16 precision (heads and LayerNorm overflow), Expand→Tile, the uint8 YUV packing and warp, the recurrent state plumbing, and thermals.

### Cited Findings
- **comma's runtime is tinygrad, not SNPE**, per [SConscript](https://github.com/commaai/openpilot/blob/ec95db3f1fa19f76940497fedfdb62e09ea19912/openpilot/selfdrive/modeld/SConscript) and [helpers.py](https://github.com/commaai/openpilot/blob/ec95db3f1fa19f76940497fedfdb62e09ea19912/openpilot/selfdrive/modeld/helpers.py):
  - The device build compiles the ONNX with `DEV=QCOM IMAGE=1 FLOAT16=1 …`.
  - On macOS it compiles with `DEV=METAL JIT=2`, on PC with `DEV=CPU:LLVM`.
  - The big model runs on `USB+AMD:LLVM` (the chestnut eGPU).
- **Local measurements** (M1 Pro, onnxruntime 1.30.0, random/synthetic inputs), on [v0.11.0 driving_vision.onnx](https://github.com/commaai/openpilot/blob/v0.11.0/selfdrive/modeld/models/driving_vision.onnx) and [driving_supercombo.onnx](https://github.com/commaai/openpilot/blob/ec95db3f1fa19f76940497fedfdb62e09ea19912/openpilot/selfdrive/modeld/models/driving_supercombo.onnx):
  - Conv + Gemm + MatMul MACs: about 0.81 G (vision) and about 0.85 G (combined).
  - CPU EP: 13.6 ms/run (vision), 17.0 ms/run (combined).
  - CoreML EP, default (NeuralNetwork) format: "number of nodes supported by CoreML: 0", so everything falls back to CPU (13.8 ms).
  - CoreML EP with `ModelFormat=MLProgram`: 3 partitions, 245 of 251 nodes on CoreML. 2.96 ms/run with `MLComputeUnits=ALL`, 1.78 ms/run with `CPUAndNeuralEngine`.
  - Parity on a synthetic image vs the CPU FP32 reference (raw, pre-decode outputs): CPUAndGPU max |Δ| 0.11. ALL / CPUAndNeuralEngine max |Δ| 1.86 on lane-line raw outputs and 1.08 on lead raw outputs. So ANE FP16 visibly perturbs the heads and must be validated on real frames.
- **Jetlink for iPhone** (experimental community PR, closed, 2026-09-27) — [zoompilot/jetlink PR #9](https://github.com/zoompilot/jetlink/pull/9); [ScriptDrifter/jetlink](https://github.com/ScriptDrifter/jetlink):
  - It runs openpilot's large driving model on an iPhone 17 Pro using "onnxruntime 1.29.0 + CoreML via a C shim".
  - Timing: "17.7 / 21.5 / 33.9 ms" mean/p99/max over 1,201 frames at 20 Hz.
  - Pitfalls the authors list:
    - "Expand → Tile (as every CoreML build)".
    - "policy LayerNorm inputs ÷ 8 in fp16 (they reach 1,189, whose square overflows fp16)".
    - "vision heads (24 nodes, 4 MB) in fp32. In fp16, road_transform failed parity … lane_lines_prob error 0.080".
    - "The phone's GPU is too slow for the policy (154 ms p99 GPU-only)".
    - "Throttles with heat (~30-minute drive)".
    - "The 1.7 GB model on 8 GB phones is untested"; it needs "CPU keep-warm".
- comma's own 2026 ML-bugs post reports FP16 overflow in a vision encoder's residuals ("past FP16's 65,504 limit leading to inf") and BF16 quantisation of speed outputs ("BF16 can only represent speeds in steps of 0.125 m/s"). Both are precision hazards relevant to Core ML FP16 — [comma blog: ML bugs](https://blog.comma.ai/ml-bugs/)
- modeld itself checks `if self.chestnut and not np.all(np.isfinite(model_output)): raise RuntimeError("model output not finite")` for the big model — [modeld.py](https://github.com/commaai/openpilot/blob/ec95db3f1fa19f76940497fedfdb62e09ea19912/openpilot/selfdrive/modeld/modeld.py)
- The warp from camera resolution to 2×512×256 YUV is a separate tinygrad kernel (`compile_warp.py … --layout yuv420 --frames 2`), not part of the ONNX — [SConscript](https://github.com/commaai/openpilot/blob/ec95db3f1fa19f76940497fedfdb62e09ea19912/openpilot/selfdrive/modeld/SConscript)
- Op set of the combined ONNX: Gemm 82, Relu 64, Conv 60, Add 47, Gelu 20, Mul 19, Slice 11, Reshape 9, Concat 8, MatMul 8, Transpose 7, Cast 7, plus LayerNormalization, GatherND, Where, Softmax, Expand, ReduceL2/ReduceMean, Clip (local measurement on [driving_supercombo.onnx](https://github.com/commaai/openpilot/blob/ec95db3f1fa19f76940497fedfdb62e09ea19912/openpilot/selfdrive/modeld/models/driving_supercombo.onnx))

### Inferences
- **Easiest route.** Use the ONNX Runtime iOS package with the CoreML EP and `ModelFormat=MLProgram` (not the default). Either use the split v0.11.0 vision + policy files, which make the queues easy to manage in Swift, or use the combined file and feed `next_state_*` back as `state_*`. Expect a few ms per frame on an A16–A18 class device, so 20 Hz is easy. The real cost is the warp (two 512×256 views) and the YUV packing, which are cheap in Metal or vImage.
- **Alternative route.** Convert to an `.mlpackage` (for example onnx2torch → coremltools). The same fixes apply: Expand→Tile, FP32 heads, a scaled LayerNorm, and uint8→fp16 input casting done outside the model.
- Validate ANE vs GPU vs CPU parity on real road frames before trusting distances. Jetlink's results and our synthetic test both show FP16 head errors.
- Thermal throttling on 30-minute drives is a real risk for continuous in-car use, especially with our YOLO detector running at the same time.

### Gaps
- I did not run the model on an actual iPhone in this research; iPhone numbers come only from the Jetlink PR (big model, iPhone 17 Pro).
- Small-model iPhone latency for older devices (A14/A15) is untested.
- No public Core ML `.mlpackage` conversion of the small model was found.

---

## 6. Limits (what it cannot do)

### Takeaway
The model is an **ego-centric driving model, not an object detector**. It cannot replace per-vehicle detection or placement for an all-vehicles top-down map:
- It outputs at most one in-path lead (plus "future lead" variants), with no boxes and no class (car, bus or motorbike).
- It reports nothing about side, oncoming or adjacent-lane vehicles and no pedestrians.
- It reports only 4 lane lines and 2 road edges (one left, one right), sampled from 0 to 192 m ahead.
- Its view is narrow (≈31° and ≈59° HFOV after warping), so close side traffic is out of view.
- It is trained on comma-fleet data from comma's own cameras, and is untested on motorbike-dense traffic.

### Cited Findings
- Output sizes fix the capacity: `lead` is 3×6×4 (one lead at 3 time offsets), `NUM_LANE_LINES = 4`, `NUM_ROAD_EDGES = 2`. There is no box, class, or multi-object output in the 2576-float vector — [constants.py](https://github.com/commaai/openpilot/blob/ec95db3f1fa19f76940497fedfdb62e09ea19912/openpilot/selfdrive/modeld/constants.py); [ONNX output_slices](https://github.com/commaai/openpilot/blob/ec95db3f1fa19f76940497fedfdb62e09ea19912/openpilot/selfdrive/modeld/models/driving_supercombo.onnx)
- `LeadDataV3.prob` is the "probability that car is your lead at time t" — [log.capnp](https://github.com/commaai/openpilot/blob/ec95db3f1fa19f76940497fedfdb62e09ea19912/openpilot/cereal/log.capnp)
- radard builds only `leadOne` and `leadTwo` from `leadsV3[0]` and `leadsV3[1]` — [radard.py](https://github.com/commaai/openpilot/blob/ec95db3f1fa19f76940497fedfdb62e09ea19912/openpilot/selfdrive/controls/radard.py)
- Official limitations include:
  - Pedestrians and cyclists.
  - Stopped vehicles in the same lane.
  - Close cut-ins.
  - "traffic signs or stop lights, which are not detected by openpilot".
  - Bright light, poor visibility.
  - Source: [docs/LIMITATIONS.md](https://github.com/commaai/openpilot/blob/ec95db3f1fa19f76940497fedfdb62e09ea19912/docs/LIMITATIONS.md)
- OP-Deepdive on the older supercombo: it "cannot detect conical barrels, pedestrians, and bicycles", "cannot distinguish the types of lane lines, such as dotted lines and solid lines", and "fails to detect the leading vehicle at night" — [arXiv 2206.08176](https://ar5iv.labs.arxiv.org/html/2206.08176)
- Lane lines and road edges are visualisation-only auxiliary outputs, not used for steering. That may mean less tuning pressure on their accuracy — [arXiv 2504.19077](https://arxiv.org/html/2504.19077v1)
- **Traffic side.** A 2-way one-hot input (right-hand vs left-hand traffic) exists. Since v0.8.16 RHD is auto-detected by the driver-monitoring model ("Auto-detect right hand drive setting with driver monitoring model") — [RELEASES.md](https://github.com/commaai/openpilot/blob/ec95db3f1fa19f76940497fedfdb62e09ea19912/RELEASES.md); [modeld.py](https://github.com/commaai/openpilot/blob/ec95db3f1fa19f76940497fedfdb62e09ea19912/openpilot/selfdrive/modeld/modeld.py)
- Model frame FOVs follow from the intrinsics in [model.py](https://github.com/commaai/openpilot/blob/ec95db3f1fa19f76940497fedfdb62e09ea19912/openpilot/common/transformations/model.py): fl 910 and 455 px on a 512-px-wide image, i.e. about 31.4° and 58.7° HFOV (computed).

### Inferences
- A vehicle 5 m ahead and 3.5 m to the side sits about 35° off-axis, outside even the wide view (±29°). Motorbikes filtering alongside the car will be invisible to the model.
- With a road-edge range of 0–192 m and a 33-point quadratic grid, the nearest samples are at 0, 0.19, 0.75, 1.7, 3 m. Usable for a top-down map, but only for the forward cone.
- The "lead" is defined by the model's notion of *your* path. In lane-less Vietnamese traffic with motorbikes weaving, the lead may flicker between objects or ignore small two-wheelers. This is untested.

### Gaps
- No data on motorbike or scooter leads, bus or truck leads at close range, or dense mixed traffic.
- No data on the share of non-US data in training.

---

## 7. Could openpilot's road and path and lead outputs complement our YOLO + geometry pipeline?

### Takeaway
Plausibly yes, as a **road-geometry and ego-motion engine** rather than a vehicle engine. Its road edges, lane lines, ego path, camera height, pitch and yaw self-calibration, and vision ego speed are exactly the scene-level quantities that our "class height ÷ box height" geometry lacks. One in-path lead with distance, speed and std can act as an extra range anchor. All other vehicles (side, oncoming, motorbikes) must still come from YOLO plus a better per-vehicle range method. That method can use the openpilot-estimated ground plane: camera height, pitch and the road-edge z profile, applied to box bottoms. This is design inference, not something anyone has published or validated.

### Cited Findings
- Available scene-level outputs:
  - Lane lines and road edges with 3-D (y,z) at known x and per-line std.
  - The ego plan: position, velocity and acceleration over 10 s, with std.
  - `pose` (ego velocity and rotation rate).
  - `road_transform` (camera height).
  - Lead x,y,v,a with std and probability.
  - Sources: [fill_model_msg.py](https://github.com/commaai/openpilot/blob/ec95db3f1fa19f76940497fedfdb62e09ea19912/openpilot/selfdrive/modeld/fill_model_msg.py); [parse_model_outputs.py](https://github.com/commaai/openpilot/blob/ec95db3f1fa19f76940497fedfdb62e09ea19912/openpilot/selfdrive/modeld/parse_model_outputs.py)
- openpilot already self-calibrates mount pitch, yaw and height from these outputs (calibrationd), giving a ready-made algorithm to port — [calibrationd.py](https://github.com/commaai/openpilot/blob/ec95db3f1fa19f76940497fedfdb62e09ea19912/openpilot/selfdrive/locationd/calibrationd.py)
- openpilot fuses an independent range sensor with the vision lead via a likelihood match on (d, y, v) using the model's stds. This is a template for fusing a YOLO-plus-geometry track with the openpilot lead — [radard.py](https://github.com/commaai/openpilot/blob/ec95db3f1fa19f76940497fedfdb62e09ea19912/openpilot/selfdrive/controls/radard.py)

### Inferences
- **Proposed hybrid:**
  1. Warp each frame into openpilot's two views and run the small model at 20 Hz (about 2–5 ms on the ANE).
  2. Take `rpyCalib` (via a calibrationd-style loop), camera height, and the near-field road-edge and lane z-profile to define a ground plane in the camera frame.
  3. For every YOLO box, intersect the box-bottom ray with that ground plane (flat-ground or road-profile) to get range and lateral offset. Keep class height ÷ box height only as a weak prior.
  4. For the YOLO box best matching the openpilot lead (Laplacian match on d and y, as in radard), fuse range and speed with the lead's x, v and std.
  5. Draw the road edges and lanes onto the top-down map in the same metric frame (x forward, y right).
- This keeps every vehicle on one consistent ground-referenced frame, removing the main inconsistency of per-class height priors. openpilot supplies the calibration and road shape that a single phone camera otherwise cannot observe directly.
- **Main risks:**
  - Domain shift from the iPhone or dashcam optics. Validate lead x against tape and LiDAR clips; validate road-edge y against known lane widths of about 3.5 m.
  - FP16 head accuracy on the ANE.
  - Visualisation-grade (not control-grade) lane and edge quality.
  - Calibrationd's "straight and fast > 15 mph" requirement, which may rarely be met in city traffic. A vanishing-point fallback, or a manual mount calibration, would be needed.

### Gaps
- No published example combines openpilot outputs with a separate per-vehicle detector for multi-object ranging.
- No measured accuracy of openpilot's camera-height or road-plane estimates on non-comma mounts.
