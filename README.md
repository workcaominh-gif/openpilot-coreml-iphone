# openpilot-coreml-iphone

How comma.ai's openpilot driving-vision model (v0.11.0, MIT) was converted from ONNX to Core ML and run on an iPhone camera feed inside the Gap Cat app, and what the app did with its output: four lane lines and two road edges out to 192 m, the model's lead car, and a blue "ribbon" drawn on our lane that stops at the lead. The repo has the conversion script, the camera-to-model warp and YUV packing in Python, the output decoding and ribbon geometry, the Swift reference files from the app, a demo video rendered with the ONNX model on a comma2k19 clip, and the notes behind each decision. On the iPhone 15 Pro the model stage took 4.1 ms p50 in one 10-second benchmark. On Vietnamese streets the app's owner judged openpilot's lanes and path better than TwinLiteNet+; that was an eyeball judgement, no metric was taken. A negative result is included: a small collision head on openpilot's 512-d hidden state scored 0.61 AP on our 300-video split, against 0.836 to 0.905 for the other models there.

## Demo

<!-- inline-videos -->
**Demo** ([full-quality file](media/demo.mp4))

https://github.com/user-attachments/assets/e51dc900-8377-47ab-b73b-5799fc3310bb


[media/demo.mp4](media/demo.mp4): 12 seconds of one comma2k19 highway segment (US, daytime), rendered by `scripts/render_demo.py` with the original `driving_vision.onnx` on CPU. Red = road edges, white = lane lines (brighter = surer), blue = ribbon between the two lane lines of our lane, ending at the lead with the number being the lead distance. In this clip the model's lead probability stayed above 0.5 for all 240 frames and its lead distance ran from 20.4 m to 78.1 m (`results/demo_frames.json`). This is the ONNX model on a Mac, not the Core ML model on a phone.

## Results

| Item | Value | Source |
|---|---|---|
| openpilot model stage, iPhone 15 Pro, p50 (Core ML, High tier, 10-s clip, device bench) | 4.1 ms | [^1] |
| same bench, TwinLiteNet+ lane stage p50 (for comparison) | 11.1 ms (34 runs) | [^1] |
| ONNX Runtime CPU, M1 Pro, vision model, synthetic input | 13.6 ms | [^2] |
| ONNX Runtime + Core ML (MLProgram), M1 Pro, vision model, synthetic input | 2.96 ms (all units), 1.78 ms (CPU + Neural Engine) | [^2] |
| ONNX Runtime CPU, warp + YUV pack + model, per frame, 12-s demo, this release | p50 18.0 ms, p95 19.7 ms (Mac, 4 threads) | `results/demo_frames.json` |
| Core ML vs ONNX on Vietnamese frames, lead distance | within 0.1 m | [^3] |
| Core ML vs ONNX on Vietnamese frames, lane lines | within 0.06 m | [^3] |
| Hidden-state "op-head" collision model, AP on our 300-video Nexar split | 0.61 | [^4] |
| ... same split: kd_vn ViT-S / R3 ViT-S / BADAS-Open | 0.836 / 0.852 / 0.905 | [^4] |
| ... same split: FastViT-T12 taught by kd_vn / by BADAS-Open | 0.696 / 0.769 | [^4] |
| openpilot lanes vs TwinLiteNet+ on Vietnamese streets | judged better by eye (16 Nov 2026), accuracy not measured | [^5] |
| Lead distance error against ground truth, either source | not measured | |
| Ribbon / lane quality on the phone | not measured (looked at by the owner only) | |

The task brief for this repo quoted "lane model p50 11.1 ms on iPhone 15 Pro" for openpilot. The file says otherwise: in the table of `results/perf_tier_iphone15pro.md`, 11.1 ms is the TwinLiteNet+ "lane p50" of the baseline row (and also the total p50 of the Low tier); openpilot's own column reads 4.1 ms (High, forced) and "not timed" in the baseline row. The figure used here is 4.1 ms. It comes from one 10-second clip on one phone at thermal state "fair" and is not a distribution over drives.

## What worked and what failed

Worked:
- The conversion. The ONNX uses opset 20 operators that onnx2torch lacked (Cast, tanh GELU, ReduceMean/ReduceL2 with axes as inputs, Reshape 19); five small custom converters fixed that, and the YUV420 packing (BT.601 video range, four Y sub-images plus U and V) was put inside the Core ML graph so the app does no per-pixel CPU work. Parity with ONNX on Vietnamese frames was within 0.1 m on the lead and 0.06 m on lane lines [^3]. This check was run in October 2026; it was not re-run for this release because coremltools is not installed on the staging Mac and nothing may be downloaded.
- Four lane lines, two road edges (33 points to 192 m each) and a lead from one network, at about 4 ms on the phone.
- The owner saw openpilot's lanes and path as clearly better than TwinLiteNet+ on Vietnamese city streets, and that the far end of its path shows which way the car is steering. The app made openpilot the primary lane source (16 Nov 2026) [^5]. Not measured.

Failed or weak:
- Distance to the car ahead was not good enough to be the only source. In the first trial (4 Oct) the verdict was "not the fix for vehicle distance or placement"; the model sees road plus one lead, was trained on comma's cameras and mostly US highways, and a phone filming a screen distorted the picture [^6]. The app later switched between YOLO26n and openpilot as lead source several times (see `docs/LEAD_LANES_STATE.md`, `docs/GAPCAT_OP_RIBBON_LEAD.md`).
- Observed faults on Vietnamese streets: the left road edge sits too close to the left lane line on wide roads, and the model sometimes draws double solid lines on the right where it takes the pavement for road [^6].
- Neural Engine glitch: with Core ML compute units `ALL` a few frames returned an all-zero hidden state or garbage (about 0.4% of 239 scanned frames on the Mac); `CPU_AND_GPU` and `CPU_ONLY` were correct. The app uses `ALL`; whether the phone glitches too was "being checked" (unverified) [^7].
- The blue ribbon was redesigned three times in two days (ends at the lead; full length from the bottom edge with no gating; ends at the lead again) and was then switched off by a flag (`RibbonFeature.enabled = false`) on 4 Dec 2026 in the FCW-small-models branch [^8]. The on-phone look was never measured.
- Warp parity between the Python (OpenCV) warp and the app's CoreImage warp is not exact: pixel MAE 2.4 to 11 grey levels, hidden-state cosine 0.82 to 0.99 on 6 frames [^7].

### Negative result: openpilot features as a collision head

Idea: the app already runs openpilot every frame, and its output `hidden_state` (512-d, slice 1064:1576) comes for free, so a small causal GRU (2 x 192, 0.54 M parameters, 16 frames at 8 fps) on top of it could be a nearly free collision model, taught by the ViT-S kd_vn model plus hard labels. Result on our own 300-video Nexar split: AP 0.61 for the head taught by kd_vn, below its teacher (0.836) and every other student on the same windows [^4]; agreement with kd_vn was loose (median |dRisk| 0.059, 95th percentile 0.864). The split's 0.26 hours of normal driving could not resolve 0.5, 1 or 2 false alerts per hour, so event recall at those budgets is "not measured" [^4]. A smoke test on 68 Vietnamese clips (3 Dec) had the head at 0.81 against 0.86 for kd_vn at clip level, with the head never firing a warning onset where the teacher fired in 9 of 14 events; the smoke numbers were flagged in the notes as saying nothing about quality [^7]. An earlier full fine-tune with openpilot ego inputs (16 Nov) was recorded as "no significant gain" (unverified here, a one-line entry in the author's log). Reason it likely failed is unproven: the features are trained for lanes and lead, not for rare crashes, and the warp offset moves them.

## How it works

```mermaid
flowchart LR
  C[camera frame, focal + horizon] --> W[two homography warps to 512x256: narrow f=910, wide f=455]
  W --> Y[YUV420 pack 6x128x256, now + 0.2 s before]
  Y --> M[driving_vision, Core ML fp16, output 1x1576]
  M --> L[4 lane lines + 2 road edges, 33 points to 192 m]
  M --> D[lead x, y, v, probability]
  M --> P[pose: speed, camera height]
  M --> H[hidden_state 512, negative experiment]
  L --> R[blue ribbon between lines 1 and 2]
  D --> R
  R --> V[drawn on the picture]
```

1. Warp. The model never sees raw pixels. Each frame is warped into two fixed virtual pinhole cameras, narrow (focal 910 px, principal point 256, 47.6) and wide (focal 455 px, 256, 151.8), both 512x256 and level with the road. The real camera's focal length and horizon row give the pitch (`geometry.warp_maps`, mirrored by `CIPerspectiveCorrection` in `swift/OpenpilotModel.swift`).
2. Input. Two frames per view, the newest and the one 0.2 s earlier. Each is packed as 6 channels of 128x256: four Y sub-images (even/odd rows and columns), then U and V (`geometry.pack_yuv`; inside the Core ML graph in `export_coreml.py`). The model has no speed or CAN input.
3. Outputs used (slices from the model's own metadata): `lane_lines` 117:645 (4 lines, outer left, left, right, outer right; y and z at 33 distances, means then log-stds), `lane_lines_prob` 645:653, `road_edges` 653:917 (2), `lead` 917:1061 with `lead_prob` 1061:1064, `pose` 87:99 (forward speed), `road_transform` 105:117 (camera height), `hidden_state` 1064:1576. Distances are `192*(i/32)^2` metres, so the points are dense near the car and sparse far away.
4. Ribbon. The band between lane lines 1 and 2 (our lane), projected with the same focal and horizon, from 4.5 m. With a lead 6 to 38 m away it ends at the lead, the edges closing to a tip over at most 4 m, the tip sideways place clamped to our lane; a lead nearer than 6 m: no ribbon; a lead beyond 38 m or none: the full-length ribbon (`geometry.ribbon_polygon`, rules from `docs/GAPCAT_OP_RIBBON_LEAD.md`; the app version is `swift/OpenpilotRibbon.swift`, which later also extended the ribbon down to the bottom row of the picture).
5. Lead distance. `lead[0]` (x of the t = 0 hypothesis) is metres ahead of the camera. The app accepts it between 1 and 200 m and keeps the probability next to it; openpilot's own radar code subtracts 1.52 m to get the bumper distance (`docs/openpilot_model_notes.md`).

Per-stage timings, tier switches (openpilot is off in the Low performance tier) and the stagger rule (openpilot never runs in a TwinLite frame, never skipped twice in a row) are in `results/perf_tier_iphone15pro.md`.

Related repo (same model's lane lines feeding a lane-departure rule, comma2k19 scoring): https://github.com/workcaominh-gif/lane-departure-openpilot . Here that rule is not repeated.

## How to run

Tests (synthetic geometry only, no model needed):

```bash
pip install numpy==1.26.4 opencv-python==4.7.0 pytest==9.1.1
scripts/run_tests.sh          # prints "5 passed"
```

Demo (needs `onnxruntime`, ffmpeg, a comma2k19 segment `video.mp4`, and `driving_vision.onnx` from openpilot v0.11.0, see `release/CHECKPOINTS.md`):

```bash
pip install onnxruntime==1.23.2
python scripts/render_demo.py SEGMENT/video.mp4 media/demo_rerun.mp4 \
    --onnx driving_vision.onnx --focal 910 --horizon 0.5 --start 20 --seconds 12 --log results/rerun_frames.json
```

For a phone video use the camera's real focal length in pixels and the horizon row (0 to 1 from the top); the defaults are comma2k19's. Conversion to Core ML (macOS, needs `coremltools onnx onnx2torch torch`, versions not recorded):

```bash
python src/openpilot_coreml/export_coreml.py --onnx driving_vision.onnx --out release/OpenpilotVision.mlpackage --precision fp16 --check VIDEO.mp4
```

Verified in a clean shell on 7 Dec 2026 (macOS, Python 3.10): the tests (5 passed) and the demo command above, which produced `media/demo.mp4` (the exact frame count and timings are in `results/demo_frames.json`). The conversion script and `--check` were **not re-run** (no coremltools on this machine, nothing downloaded); its Python syntax was checked and it ran in October 2026 on the author's machine. The Swift files are reference copies that need the rest of the app (`RibbonShape`, `LaneFusion`, `ModelCache` and others) and were not compiled here. `negative/op_head/` imports two private helper modules and is not runnable here.

## Checkpoints

No weights of our own. The model is openpilot v0.11.0 `driving_vision.onnx` (fetch from comma.ai's repo) and its converted `OpenpilotVision.mlpackage`; paths, sizes and sha256 of both are in `release/CHECKPOINTS.md`. Nothing is uploaded from this repo.

## Data and licences

openpilot and comma2k19 are MIT, both from comma.ai; the 300-split figures come from Nexar data (Nexar Open Data License); TwinLiteNet+ (MIT) was the by-eye baseline. Our code is MIT. Details and the Nexar citation are in `NOTICE.md`. openpilot's README says it is "alpha quality software for research purposes only", and comma states no separate licence for the trained weights (`docs/openpilot_model_notes.md`, section 4); get legal advice before shipping them in a product.

## Limitations

- Camera: the model was trained on comma devices. A phone's focal length and horizon are estimates, there is no lens-distortion correction, and the lateral metres depend on the assumed camera height (the model's own height output is available but the app mostly used 3.5 m lane width assumptions).
- One lead only; in lane-less Vietnamese traffic with motorbikes weaving, the lead may flicker or ignore small two-wheelers (analysis in `docs/openpilot_model_notes.md`, unverified on our data).
- The timing is one clip on one phone (iPhone 15 Pro, iOS 27.2 per the bench log); other phones and sustained drives are not measured (the first live trial reported "heat serious").
- The demo is a US highway at daytime in ONNX on a Mac. The Vietnamese street comparison cannot be shown here because those videos are third-party.
- The path ("plan") output of the policy network was used only in the first trial; the app's ribbon is built from the lane lines, not the plan.

## Citation

- comma.ai. openpilot, v0.11.0. https://github.com/commaai/openpilot (MIT).
- comma.ai. Learning to Drive from a World Model. arXiv:2504.19077, 2025.
- Schafer, H., Santana, E., Haden, A., Biasini, R. A Commute in Data: The comma2k19 Dataset. arXiv:1812.05752, 2018.
- Che, Q.-H., Le, D.-T., Pham, M.-Q., Nguyen, V.-T., Lam, D.-K. TwinLiteNetPlus. https://github.com/chequanghuy/TwinLiteNetPlus
- Moura, Daniel C., and Zvitia, Orly. "Nexar Collison Dataset." Hugging Face, 2025, https://huggingface.co/datasets/nexar-ai/nexar_collision_prediction

[^1]: `ios/reports/perf-tier/README.md` in the private app repo (copied to `results/perf_tier_iphone15pro.md`), table "iPhone 15 Pro (A17 Pro)": High (forced) row, openpilot p50 4.1; baseline row lane p50 11.1 (34).
[^2]: `ios/research_notes/Consistent monocular vehicle placement/openpilot_model.md` (copied to `docs/openpilot_model_notes.md`), section 5, local measurements dated 4 Oct 2026, ONNX Runtime 1.30.0; synthetic inputs.
[^3]: `docs/recap/phase0-log-ios-session.md`, row R46 (4 Oct 2026): "Parity on VN frames: lead within 0.1 m, lanes within 0.06 m. No phone ms/frame recorded". The script's `--check` prints this comparison on four frames of a clip.
[^4]: `fastvit_v2_2026-12-04/eval_nx_badas/eval.md` (copied via the sibling repo to `results/split300_eval.md`), line "AP (mean of the 0.5/1/1.5 s cuts)", model key `op_head_kdvn_taught`. Sibling repo: https://github.com/workcaominh-gif/tiny-collision-students (staged, not yet public at the time of writing).
[^5]: `docs/recap/main-session.md` lines on "openpilot vs TwinLite" (16 Nov 2026) and the author's memory note "openpilot-lanes-vn"; an observation, not a measurement.
[^6]: `docs/recap/phase0-log-ios-session.md`, section on openpilot (4 to 6 Oct 2026).
[^7]: `docs/GAPCAT_FCW_OP_HEAD.md` (copied to `docs/op_head_notes.md`), sections 2, 5 and 6 (3 Dec 2026).
[^8]: `docs/FCW_SMALL_MODELS_STATE.md` (4 Dec 2026), line "Blue ribbon removed: `RibbonFeature.enabled = false`"; ribbon history in `docs/GAPCAT_OP_RIBBON_LEAD.md` and the branch logs.
