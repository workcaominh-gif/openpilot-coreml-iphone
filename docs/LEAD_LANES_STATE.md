# Lead car and lanes: YOLO26n and TwinLite back (4/12/2026)

Owner order: "reenabling distance and chosen car ahead with yolo26n, and reenabling twinlitenet for lanes detection and departure".

What changed (branch feat/yolo-lead-twinlite, from feat/loop-v1):
- `YoloRole.signsOnly = false`: YOLO26n finds cars again at the pipeline rate (saved "Tần suất", default 10), with signs and lights. YOLO26s stays removed.
- Lead source default: YOLO26n (`LeadPick.gapCat`, saved raw value unchanged; label "YOLO26n"). The picker is visible to drivers. openpilot's lead is used only when picked and openpilot is on.
- TwinLite lane lines, green lane zone and path are drawn again when "Nhận diện làn đường" is on. LDW still comes from TwinLite. The straight red cross line is skipped while TwinLite lines are drawn (the crossed line is already red).
- openpilot dashed lanes sit behind a new setting "Vạch làn openpilot" (`settings.opDashes`, default off). openpilot itself keeps running (speed, HUD, blue ribbon, optional lead).
- Migration `yoloLeadV3` (once): lead pick to gapCat, YOLO and TwinLite on, opDashes off. The openpilot switch is untouched.
- FCW untouched (learned model only). The distance warning is the old YOLO-distance feature.

Not verified: no device build, no phone run. CPU load of YOLO26n at the old rate + TwinLite + openpilot + FCW is UNVERIFIED; the repo has only a Mac CPU_ONLY figure (YOLO26n 37 ms per call, docs/hydra_h2h.md), no iPhone numbers.
