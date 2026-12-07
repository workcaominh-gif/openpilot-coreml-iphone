# Performance tier: before / after (18/11/2026)

Code: `ios/DistanceCamera/PerformanceTier.swift` (logic, tested in `ios/tests/perftier`), wired in `CameraController.applyAppSettings`.
Clip: `webui/data/clip_00132.mp4` (Nexar, 10 s, collision), Camera layer on the phone, Minimal layer in the Simulator (bench defaults).
Forced with `APP_ARGS="--perf-tier low|high"`; `--perf-device iPhone12,8` pretends to be an iPhone SE 2 (A13) to test the automatic choice.

## What each tier turns off

| | High | Medium | Low |
|---|---|---|---|
| When (Auto) | A15+ chip, cool, normal power | A15+ with Low Power Mode **or** serious heat | A12–A14 chip (XS/XR, 11, SE 2, 12), critical heat, or Low Power Mode **and** serious heat |
| Car detector | Auto (YOLO26s at night) | YOLO26n only | YOLO26n only |
| Lane model | Auto (Medium at night) | Small only, ≤ 4/s | Small only, ≤ 2/s (LDW minimum) |
| Car detections | as set (Minimal smooth scene 10/s) | as set, no 10/s boost | ≤ 5/s |
| Camera | as set | as set | 720p, ≤ 15 FPS |
| openpilot lanes | on | on | **off** (lane centre from TwinLite; no openpilot speed estimate) |
| Appearance embeddings | on | on | **off** (tracker by motion/position, as `--no-appearance`) |
| Vehicle heading, heat map | on if set | off | off |
| Learned FCW model | every 0.125 s | every 0.125 s | every 0.25 s (same model, CPU) |
| Detector + lane compute units | all | all | CPU + Neural Engine (at load) |

A setting changed by hand in Settings (its UserDefaults key exists, or a launch argument) always wins over the tier.
Heat protection (serious: 15 FPS, lanes 2/s; critical: lanes paused, cars 5/s) still applies on top.
Collision warnings (learned model + TTC danger rule) stay on in every tier.

## iPhone 15 Pro (A17 Pro), device_bench.sh, realtime pace

This phone has three saved choices that the tier keeps: car detection 15/s, detector Auto, heat map on.

| run | total p50 / p95 ms | detect p50 / p95 | lane p50 (runs) | appearance p50 | openpilot p50 | learned latency p50 · run / skipped | FCW callout |
|---|---|---|---|---|---|---|---|
| before (HEAD) | 25.8 / 42.2 | 6.6 / 9.8 | 11.1 (34) | 11.8 | (not timed) | 82.7 · 56 / 9 | 7.93 s learned |
| High (forced) | 29.0 / 45.4 | 7.6 / 10.3 | 11.9 (34) | 13.3 | 4.1 | 91.2 · 46 / 19 | 7.93 s learned |
| Low (forced) | **11.1 / 28.2** | 7.4 / 15.3 | 14.1 (20) | off | off | 78.4 · 33 / 0 | 8.07 s learned |
| Auto as iPhone12,8 → Low | 11.1 / 26.8 | 7.6 / 14.3 | 15.3 (20) | off | off | 77.9 · 33 / 0 | 8.07 s learned |
| Low, `--perf-units all` | 11.7 / 28.1 | 8.5 / 16.3 | 13.7 (20) | off | off | 79.0 · 33 / 0 | 8.07 s learned |

Learned-model CPU time per second of video: before ≈ 56 × 83 ms / 10 s ≈ 460 ms/s (half a core, plus busy skips);
Low ≈ 33 × 78 ms / 10 s ≈ 260 ms/s. Low's first learned warning window 3.13 s (High on a warm phone: 7.37 s, its busy
skips lost the early windows); first danger window 7.63 s vs 7.50 s; the spoken collision callout 0.14 s later.
CPU + Neural Engine vs all units: no difference on this phone (detect p50 7.4 vs 8.5 ms).
The High run was slower than "before" because the phone was warmer (thermal "fair"), not because of the code.

## Simulator (iPhone 16e, Mac timings, Minimal layer), replay_bench.sh, every frame

| run | frames processed | total p50 / p95 ms | detect p50 | lane p50 (runs) | appearance p50 | learned windows | alerts | callouts |
|---|---|---|---|---|---|---|---|---|
| before (HEAD) | 111 | 199.3 / 312.5 | 68.9 | 44.2 (37) | 99.6 | 65 | 101 | 0.73 s gap, 7.83 s FCW |
| High (forced) | 111 | 163.6 / 217.7 | 60.1 | 31.7 (37) | 80.2 | 65 | 101 | 0.73 s gap, 7.83 s FCW |
| Low (forced) | 56 | **58.8 / 97.0** | 33.5 | 22.5 (19) | off | 33 | 53 | 0.90 s gap, 8.10 s FCW |

High gives the same alerts, callouts and learned windows as before (no behaviour change). Low processes half the frames
(10/s → 5/s in Minimal), each at under a third of the cost.

Not measured: a real A12–A14 iPhone (none connected); the numbers above are an A17 Pro with the Low settings forced.
Horizon levelling (`levelMs`) is ~0 ms because the rotation is applied lazily; its cost is inside each model's input render.
