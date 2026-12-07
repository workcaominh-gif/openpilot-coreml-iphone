# Third-party work and data

| Item | Licence | Use here |
|---|---|---|
| openpilot (comma.ai), https://github.com/commaai/openpilot | MIT (Copyright 2018 Comma.ai, Inc.); its README adds an indemnification clause and a "research purposes only, not a product" disclaimer | the v0.11.0 `driving_vision.onnx` model (not redistributed here), its input layout, output slices and constants, described in `docs/` and re-implemented in `src/openpilot_coreml/geometry.py`; no openpilot source file is copied |
| comma2k19 (Schafer et al., comma.ai), https://github.com/commaai/comma2k19 | MIT | one 60-second segment (12 seconds used) is the input of `media/demo.mp4` and `media/demo.gif`; the video shows the model's lane lines, road edges, ribbon and lead distance drawn over comma2k19 frames |
| Nexar collision data | Nexar Open Data License; "Moura, Daniel C., and Zvitia, Orly. 'Nexar Collison Dataset.' Hugging Face, 2025, https://huggingface.co/datasets/nexar-ai/nexar_collision_prediction" | only the aggregate 300-video-split AP figures in `results/split300_eval.md` for the negative result; no Nexar video is included |
| TwinLiteNet+ (Che et al.), https://github.com/chequanghuy/TwinLiteNetPlus | MIT | the baseline lane model the openpilot lanes were compared with by eye; not included |
| Vietnamese dashcam videos | third-party public videos | the by-eye comparison on Vietnamese streets used them; no footage, frames, links or channel names are included |
| Our own code | MIT (`LICENSE`) | everything else |
