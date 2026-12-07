# Gap Cat: blue ribbon to openpilot's car, one crossing line (3/12/2026)

Owner's words: "showing blue ribbon from open pilot our lane pointing to the car that openpilot chosend, and hide the other openpilot dashes. The twinlitenet can run but dont need to draw just need to draw a straight line on the same line as where twinlitenet would be drawn but extend it from ego to top of screen to indicate that side of the line is crossed."

Branch feat/op-ribbon-lead (from feat/loop-v1).

- Ribbon: `OpenpilotRibbon.build(... lead:)` runs from 4.5 m to the lead's distance; the edges narrow to a tip over `tipLength` (<= 4 m); the tip is the lead projected with the ribbon's own focal/horizon, sideways place clamped to our lane. Lead nearer than 6 m: no ribbon. Lead beyond 38 m or none: today's full-length fading ribbon. No box.
- openpilot dashes (`OpenpilotDrawing`) are built and drawn only with Settings -> Lane debug.
- TwinLite drawing (lane curves, green zone, drivable area, dashed centre path) only with Lane debug. `OpLaneCrossLine.swift`: while LDW reports a side, one straight line (least squares through that line's points, extended to the view's bottom and top) in the LDW red `AlertOverlayView.red`, fading out in 0.35 s. Needs TwinLite on and LDW on.
- Tests: ios/tests/oprib. Stills: ios/reports/op-ribbon-lead (synthetic road, not real video).

Unverified: on-phone look and feel; real LDW side timing; whether a lead from `openpilotLanes.lead` should also be used when the lead pick is not openpilot (it is, today).
