# Gap Cat FCW op-head (code + smoke test, 3/12/2026)

Goal: a nearly free collision model. A small causal GRU over openpilot's per-frame `hidden_state` (the vision model the
app already runs), distilled from kd_vn (student_vits_kd_vn.pt, ViT-S, ~150 % CPU on the iPhone 15 Pro).
**Status: plumbing verified on a tiny subset. No smoke number below says anything about quality.**

## 1. The feature
- `OpenpilotVision.mlpackage` output `outputs` [1,1576] already contains `hidden_state` = slice 1064:1576, **512-d**
  (from the model's own `output_slices` metadata). No export change was needed; the app's `outputs` is untouched.
- Values are small (mean ~0, std ~0.044 per frame).

## 2. Extraction (phone parity)
- `eval/fcw/op_head/opfeat.py` ports OpenpilotModel.swift: narrow (f 910, c 256/47.6) and wide (f 455, c 256/151.8) 512x256 views
  from the same four-corner projective map, newest pair + pair 0.2 s earlier (nearest frame at 30 fps; the app uses its
  own run rate, so slightly idealised). Features sampled on kd_vn's 8 fps grid (same frame arithmetic as `decode_rgb`).
- Replay camera in the app (`CameraController.startReplay`): focal 800 px per 1920 px of the long side, horizon = BEV initial
  value 0.5, no roll. Used here. **Unverified:** the app's horizon can move during a replay (lane/flow evidence); not portable.
- **Warp parity (measured):** a Swift CoreImage port of `OpenpilotModel.warp` (CIPerspectiveCorrection) run on the Mac vs the cv2 warp,
  6 frames: pixel MAE 2.4 to 11 grey levels (visually the same picture, ~3 px offset); Core ML hidden-state cosine between the two
  warps 0.82 to 0.99 (a (3,-1) px offset raised it to 0.93 to 0.99). So cv2 features are not phone-exact.
  **Full run: produce the warps with the Swift CoreImage binary** (`w.swift` approach; source kept in the scratchpad, to be committed
  with the full-run code). The smoke test used cv2.
- **ANE glitch:** with Core ML compute units `ALL` some frames return garbage (all-zero hidden state, abs-max 262; fp16).
  `CPU_AND_GPU` and `CPU_ONLY` are correct. Extraction uses `CPU_AND_GPU`. Glitch frames found (ALL vs CPU_AND_GPU):
  - vn_-vNii8vXQeU_s0000_n0, frame 60 (t = 2.0 s at 30 fps), abs-max 262 (hidden = 0)
  - vn_1ypbbMbBU5I_s0019_n1, frame 175 (t = 5.83 s), abs-max 113 vs 21 on GPU
  - scan: 239 frames from 12 train clips (`ane_scan.py`, `ane_glitches.json` on T7): 1 further glitch, ~0.4 %. The app uses `.all`: the phone may glitch too (being checked).

## 3. Teacher
kd_vn scored on every window on MPS inside `extract.py`, from the same decoded frames (same 224 squash), logits stored with the features.
Windows as `vn_finetune.score_clips`: event clips every frame, normal clips every 2nd, anchored on the last. No cached
teacher scores from the fastvit worktree were used (none looked up).

## 4. Head and loss (`head.py`)
GRU 2x192, LayerNorm+Linear(512,192) in, one logit out; 0.54 M params, causal over 16 frames.
Loss = BCE(student, p_teacher) + 0.4 x BCE(hard label). Soft-target BCE at T=1 is the Bernoulli KL to kd_vn's own risk, so the probability scale and the app
thresholds (warn 0.90, danger 0.971) carry over. Hard labels follow vn_finetune (yes within 1.5 s of the event, no at >=2.5 s or in normal clips, gap unlabelled);
near-miss labelled positive (**unverified** which setting kd_vn used). Epoch chosen on VN val AP only. VN test never used to choose anything.
Nexar: not used (train/val videos not local; test-public must stay clean for Nexar evaluation anyway).

## 5. Smoke numbers (SMOKE, 68 clips: train 26, val 18, test 24; 40 epochs, best epoch 1 on val)
- Train 662 windows, val 466 windows, test 566 windows. The head overfits at this size, as expected.
- VN test subset clip-level AP (crash+near-miss vs normal, cuts 0.5/1/1.5 s): head 0.81, kd_vn 0.86. Crash only: head 0.83, kd_vn 0.98.
- Agreement with kd_vn: |dRisk| median 0.17, p95 0.80, logit correlation 0.40.
- Event recall at 0.5/1/2 FA/h: 0 % for **both** models, because with 10 normal test clips the threshold sits above every normal score. The metric works (the code is `recall_eval.analyse`) but is meaningless here. The teacher fires warn onsets in 9 of 14 events; the head in none.
- R3 not scored in the smoke (its checkpoint needs the danger training code); to be added for the full run.
- Per hazard splits (motorbike etc.) are produced by the same code; empty here.
Files: T7 `khoang-cach-fcw/op_head/{feat,run}`.

## 6. Phone
- Export: `head.py export` -> `FCWOpHead.mlpackage` (fp16, input `features` [1,16,512], output `risk_logit`).
  Parity vs torch on 200 val windows: max |dRisk| 0.0010, max |dLogit| 0.010 (limit 0.01 met). Latency 1.0 ms per call from Python on the Mac (not a phone number).
- Swift hook (not done): `OpenpilotModel.run` copies `out[1064..<1576]` into a 16-slot ring buffer at the 8 fps FCW rate (a frame every 0.125 s,
  timestamps from the frame clock); when full, a new `CollisionModelChoice` case (engineer-only first) runs FCWOpHead and feeds the risk into the same warn/danger thresholds.
  Needs the model to run at >= 8 fps (the stagger skips runs, so use the latest hidden state at each tick). Use `.cpuAndGPU` or check the ANE glitch before trusting `.all`.

## 7. Full run needs
- Extraction: ~2.6 s per clip with teacher on this Mac (177 s for 68 clips). ~2000 usable VN clips => about 85 min (the Swift-warp variant will differ).
- Disk on T7: about 3 KB per frame in fp16, ~120 k frames => ~0.4 GB. Training: minutes on CPU/MPS.
- Open: Swift-warp batch tool; near-miss label setting; whether to add augmentation (small shifts) to absorb the warp gap; R3 scoring.
