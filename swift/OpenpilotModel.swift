import CoreImage
import CoreML
import CoreVideo
import QuartzCore
import UIKit

// comma.ai openpilot's driving vision model (v0.11.0, MIT; export_openpilot.py: a FastViT image model), for the lanes
// of the Minimal map (the user, 2026-10-05: "use the model from comma.ai to draw the lanes on our new minimal map").
// Each frame is warped into the model's two fixed virtual cameras (narrow: focal 910 px, wide: 455 px, 512×256, level
// with the road) with this camera's focal length and the horizon (pitch); the model sees the newest pair and the pair
// from 0.2 s before. It gives 4 lane lines and the 2 road edges on the ground, out to 192 m.
final class OpenpilotModel {
    struct Result {
        let lanes: [[BEVPoint]]          // 4 lines (outer left, left, right, outer right): x right, z ahead (m from the camera)
        let laneProbabilities: [Double]  // How sure the model is of each line.
        let edges: [[BEVPoint]]          // Left and right road edges.
        let laneHeights: [[Double]], edgeHeights: [[Double]] // Each point's height below the camera (m; the road's level).
        let milliseconds: Double         // Warp + model.
        // Our forward speed (m/s) and its std from the model's `pose` output (MDN: 6 means = velocity x/y/z in the
        // device frame + rotation rates, then 6 log stds; openpilot uses it as camera odometry). Scale assumes
        // openpilot's camera (its two virtual views are rebuilt here from our focal length and horizon).
        let speed: Double, speedStd: Double
        // The lead head (output slices `lead` + `lead_prob`): the car openpilot sees ahead right now (selection 0, time 0 of its
        // 3 x 6 trajectory; lead_prob offsets 0, 2, 4 s). nil only when the distance is implausible (<= 1 m or >= 200 m) or the flag is off; low probability is kept (Lead.probability).
        let lead: Lead?
    }
    struct Lead {
        let distance: Double  // m ahead of the camera (x)
        let lateral: Double   // m, + right of the camera's centre line (y, the device frame the lane lines use)
        let speed: Double     // m/s, the lead's own speed (openpilot's radard subtracts our speed to get the relative one)
        let probability: Double
    }
    static let enabled = !ProcessInfo.processInfo.arguments.contains("--no-openpilot") && !Ablation.opTlOff
    static let distances: [Double] = (0..<33).map { 192*pow(Double($0)/32, 2) } // X_IDXS.
    private let model: MLModel
    // Diagnostic launch arguments only (never persisted): `-opUnits all|gpu|cpu` (compute units; ModelCache keys by units), `-opLeadLog YES`.
    static let unitsOverride: (MLComputeUnits, String)? = {
        let a = ProcessInfo.processInfo.arguments
        guard let i = a.firstIndex(of: "-opUnits"), i+1 < a.count else { return nil }
        switch a[i+1] { case "gpu": return (.cpuAndGPU, "gpu"); case "cpu": return (.cpuOnly, "cpu"); case "all": return (.all, "all"); default: return nil }
    }()
    static let leadLog: Bool = { let a = ProcessInfo.processInfo.arguments; if let i = a.firstIndex(of: "-opLeadLog"), i+1 < a.count { return a[i+1].uppercased() == "YES" }; return false }()
    private let context = CIContext(options: [.cacheIntermediates: false])
    private var pool: CVPixelBufferPool?
    private var frames: [(time: Double, narrow: CVPixelBuffer, wide: CVPixelBuffer)] = []
    // Output offsets (openpilot's output_slices, from the ONNX model): fixed for v0.11.0.
    private let slices: [String: Range<Int>] = ["pose": 87..<99, "lane_lines": 117..<645, "lane_lines_prob": 645..<653, "road_edges": 653..<917, "lead": 917..<1061, "lead_prob": 1061..<1064]

    init() throws {
        guard let url = Bundle.main.url(forResource: "OpenpilotVision", withExtension: "mlmodelc") else { throw Detector.error("openpilot model missing") }
        let configuration = MLModelConfiguration(); configuration.computeUnits = Self.unitsOverride?.0 ?? .all
        model = try ModelCache.model(url, configuration) // loaded once (LaunchWarmup)
    }

    // Camera pitch against the road from the horizon row (normalized, top-left): + when the horizon is below the middle.
    static func pitch(horizon: Double, focal: Double, size: CGSize) -> Double { atan((horizon-0.5)*Double(size.height)/focal) }

    // Where a pixel of a model view (u right, v down) is in the camera picture (pixels, top-left).
    private static func source(_ u: Double, _ v: Double, fm: Double, cxm: Double, cym: Double, focal: Double, pitch: Double, size: CGSize) -> CGPoint {
        let x = (u-cxm)/fm, y = (v-cym)/fm, c = cos(pitch), s = sin(pitch)
        let cy = y*c+s, cz = -y*s+c
        return CGPoint(x: Double(size.width)/2+focal*x/cz, y: Double(size.height)/2+focal*cy/cz)
    }

    private func warp(_ image: CIImage, fm: Double, cxm: Double, cym: Double, focal: Double, pitch: Double) -> CVPixelBuffer? {
        let size = image.extent.size, o = image.extent.origin
        func corner(_ u: Double, _ v: Double) -> CIVector { // Core Image counts y from the bottom.
            let p = Self.source(u, v, fm: fm, cxm: cxm, cym: cym, focal: focal, pitch: pitch, size: size)
            return CIVector(x: o.x+p.x, y: o.y+size.height-p.y)
        }
        guard let filter = CIFilter(name: "CIPerspectiveCorrection") else { return nil }
        filter.setValue(image, forKey: kCIInputImageKey)
        filter.setValue(corner(0, 0), forKey: "inputTopLeft"); filter.setValue(corner(512, 0), forKey: "inputTopRight")
        filter.setValue(corner(512, 256), forKey: "inputBottomRight"); filter.setValue(corner(0, 256), forKey: "inputBottomLeft")
        guard let corrected = filter.outputImage, corrected.extent.width > 1, corrected.extent.height > 1 else { return nil }
        let e = corrected.extent
        let fitted = corrected.transformed(by: CGAffineTransform(translationX: -e.minX, y: -e.minY))
            .transformed(by: CGAffineTransform(scaleX: 512/e.width, y: 256/e.height))
        let black = CIImage(color: .black).cropped(to: CGRect(x: 0, y: 0, width: 512, height: 256))
        if pool == nil {
            let attributes: [String: Any] = [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA, kCVPixelBufferWidthKey as String: 512,
                                             kCVPixelBufferHeightKey as String: 256, kCVPixelBufferIOSurfacePropertiesKey as String: [:]]
            CVPixelBufferPoolCreate(nil, [kCVPixelBufferPoolMinimumBufferCountKey as String: 24] as CFDictionary, attributes as CFDictionary, &pool)
        }
        var buffer: CVPixelBuffer?
        guard let pool, CVPixelBufferPoolCreatePixelBuffer(nil, pool, &buffer) == kCVReturnSuccess, let buffer else { return nil }
        context.render(fitted.composited(over: black), to: buffer, bounds: CGRect(x: 0, y: 0, width: 512, height: 256), colorSpace: CGColorSpaceCreateDeviceRGB())
        return buffer
    }

    // One frame: warped and remembered; the model runs on it with the frame from 0.2 s before (the oldest kept until then).
    func run(_ image: CIImage, focal: Double, horizon: Double, time: Double) throws -> Result? {
        let start = CACurrentMediaTime()
        let pitch = Self.pitch(horizon: horizon, focal: focal, size: image.extent.size)
        guard let narrow = warp(image, fm: 910, cxm: 256, cym: 47.6, focal: focal, pitch: pitch),
              let wide = warp(image, fm: 455, cxm: 256, cym: 151.8, focal: focal, pitch: pitch) else { return nil }
        frames.removeAll { $0.time > time || time-$0.time > 0.6 }
        frames.append((time, narrow, wide))
        let old = frames.min { abs(time-$0.time-0.2) < abs(time-$1.time-0.2) } ?? frames[frames.count-1]
        let input = try MLDictionaryFeatureProvider(dictionary: [
            "narrow_old": MLFeatureValue(pixelBuffer: old.narrow), "narrow_new": MLFeatureValue(pixelBuffer: narrow),
            "wide_old": MLFeatureValue(pixelBuffer: old.wide), "wide_new": MLFeatureValue(pixelBuffer: wide)])
        guard let array = try model.prediction(from: input).featureValue(for: "outputs")?.multiArrayValue else { return nil }
        let count = array.count
        var out = [Double](repeating: 0, count: count)
        if array.dataType == .float32 {
            let p = array.dataPointer.assumingMemoryBound(to: Float.self); for i in 0..<count { out[i] = Double(p[i]) }
        } else { for i in 0..<count { out[i] = array[i].doubleValue } }
        func block(_ name: String) -> ArraySlice<Double> { out[slices[name]!] }
        func means(_ name: String) -> [Double] { let b = block(name); return Array(b.prefix(b.count/2)) } // MDN: means, then log stds.
        // [n lines, 33 distances, (sideways m, + right; height)] on the ground: our map's x right, z ahead.
        func lines(_ name: String, _ n: Int) -> [[BEVPoint]] {
            let m = means(name)
            return (0..<n).map { i in (0..<33).map { k in BEVPoint(x: m[(i*33+k)*2], z: Self.distances[k]) } }
        }
        func heights(_ name: String, _ n: Int) -> [[Double]] {
            let m = means(name)
            return (0..<n).map { i in (0..<33).map { k in m[(i*33+k)*2+1] } }
        }
        let laneProb = Array(block("lane_lines_prob")).enumerated().filter { $0.offset % 2 == 1 }.map { 1/(1+exp(-$0.element)) }
        let pose = Array(block("pose"))
        let lead: Lead? = OpenpilotLeadHead.exported ? FramePerf.measure("openpilot_lead") { () -> Lead? in
            let m = means("lead"), p = Array(block("lead_prob"))
            guard m.count >= 4, p.count >= 1 else { return nil }
            let prob = 1/(1+exp(-p[0]))
            guard m[0] > 1, m[0] < 200 else { return nil } // no probability gate (owner, 3/12: "I dont care still allow low confidence"); prob stays in the struct // (x, y, v, a) at t = 0
            return Lead(distance: m[0], lateral: m[1], speed: m[2], probability: prob)
        } : nil
        if Self.leadLog { // GAPCAT_OP_LEAD diagnostic (-opLeadLog YES): the same slices and decode as the lead head above.
            let m = means("lead"), p = Array(block("lead_prob")), ms = (CACurrentMediaTime()-start)*1000
            var zeros = 0, bad = 0, amax = 0.0
            for v in out { if v == 0 { zeros += 1 }; if !v.isFinite { bad += 1 } else { amax = max(amax, abs(v)) } }
            let hz = out.count >= 1576 && out[1064..<1576].allSatisfy { $0 == 0 } ? 1 : 0
            let line = String(format: "GAPCAT_OP_LEAD t=%.3f units=%@ ms=%.1f lead_x=%.2f lead_prob=%.3f v=%.2f zeros=%d nonfinite=%d absmax=%.2f hidden_zero=%d",
                              time, Self.unitsOverride?.1 ?? "all", ms, m.first ?? .nan, p.first.map { 1/(1+exp(-$0)) } ?? .nan, m.count > 2 ? m[2] : .nan, zeros, bad, amax, hz)
            print(line); PerfFileLog.line(line)
        }
        return Result(lanes: lines("lane_lines", 4), laneProbabilities: laneProb, edges: lines("road_edges", 2),
                      laneHeights: heights("lane_lines", 4), edgeHeights: heights("road_edges", 2),
                      milliseconds: (CACurrentMediaTime()-start)*1000,
                      speed: pose[0], speedStd: exp(min(11, max(-20, pose[6]))), lead: lead)
    }

    // A road point (x right, z ahead, height below the camera; m) on the picture (normalized, top-left); nil behind us.
    static func project(_ p: BEVPoint, height: Double, focal: Double, pitch: Double, size: CGSize) -> CGPoint? {
        OPGeometry.project(x: p.x, z: p.z, height: height, focal: focal, pitch: pitch, width: Double(size.width), height: Double(size.height)).map { CGPoint(x: $0.x, y: $0.y) }
    }

    // Simulator only (launch argument --sim-openpilot-fixture): the Simulator's Core ML gives zeros, so a straight road with our lane 3.5 m wide
    // stands in for the model, to check how the ribbon is projected, layered and faded. Not a model output.
    static func simFixture() -> Result {
        let lines = [-5.25, -1.75, 1.75, 5.25].map { x in distances.map { BEVPoint(x: x, z: $0) } }
        let heights = lines.map { $0.map { _ in 1.3 } }
        return Result(lanes: lines, laneProbabilities: [0.9, 0.9, 0.9, 0.9], edges: [], laneHeights: heights, edgeHeights: [], milliseconds: 0, speed: 0, speedStd: 0, lead: nil)
    }
    // One lane line as the blue ribbon wants it (OpenpilotRibbon.swift); nil when the model gave no such line. Points are sorted by distance.
    static func ribbonLine(_ r: Result, _ i: Int) -> OPLine? {
        guard r.lanes.indices.contains(i), r.laneHeights.indices.contains(i), r.laneProbabilities.indices.contains(i) else { return nil }
        let pts = zip(r.lanes[i], r.laneHeights[i]).sorted { $0.0.z < $1.0.z }
        return OPLine(x: pts.map { $0.0.x }, z: pts.map { $0.0.z }, h: pts.map { $0.1 }, prob: r.laneProbabilities[i])
    }

    // Our lane on the picture from openpilot's two lines of it (3–80 m ahead, on screen), as the car choice's centre line
    // uses a lane (the dynamic centre).
    static func ourLane(_ r: Result, focal: Double, horizon: Double, size: CGSize) -> DrivingPath? {
        guard r.lanes.count == 4, r.laneHeights.count == 4 else { return nil }
        let pitch = pitch(horizon: horizon, focal: focal, size: size)
        func curve(_ i: Int) -> LaneCurve? {
            let points = zip(r.lanes[i], r.laneHeights[i]).filter { $0.0.z >= 3 && $0.0.z <= 80 }
                .compactMap { project($0.0, height: $0.1, focal: focal, pitch: pitch, size: size) }.filter { $0.y <= 1 }.sorted { $0.y < $1.y }
            return points.count >= 4 ? LaneCurve(points: points) : nil
        }
        guard let left = curve(1), let right = curve(2) else { return nil }
        var path = DrivingPath(left: left, right: right); path.horizonHint = CGFloat(horizon)
        return path
    }
}

// openpilot's lines on the camera view (the user, 2026-10-05: "show me the openpilot lines on the camera mode"): road
// edges red and solid, lane lines white and dashed (brighter the surer it is; the user, 2026-10-06: "only allow 2 solid
// lines, each on the edge of the road by the 2 red lines of openpilot"), 2–120 m ahead, in normalized picture coordinates.
struct OpenpilotDrawing {
    var lines: [(points: [CGPoint], color: UIColor, width: CGFloat, dashed: Bool)] = []
    var label = ""
    // yellow: whether the lane line at this sideways place (m, 4.5–19 m ahead) is the line between the two directions.
    init(_ r: OpenpilotModel.Result, focal: Double, horizon: Double, size: CGSize, yellow: (Double) -> Bool = { _ in false }) {
        let pitch = OpenpilotModel.pitch(horizon: horizon, focal: focal, size: size)
        func path(_ points: [BEVPoint], _ heights: [Double]) -> [CGPoint] {
            zip(points, heights).filter { $0.0.z >= 2 && $0.0.z <= 120 }.compactMap { OpenpilotModel.project($0.0, height: $0.1, focal: focal, pitch: pitch, size: size) }
        }
        for (i, line) in r.lanes.enumerated() where i < r.laneHeights.count {
            let p = r.laneProbabilities.indices.contains(i) ? r.laneProbabilities[i] : 0
            let ink = LaneFusion.sideways(line).map(yellow) == true ? UIColor.systemYellow : UIColor.white
            lines.append((path(line, r.laneHeights[i]), ink.withAlphaComponent(0.25+0.75*p), 3, true))
        }
        for (i, edge) in r.edges.enumerated() where i < r.edgeHeights.count { lines.append((path(edge, r.edgeHeights[i]), UIColor.systemRed, 4, false)) }
        label = String(format: "openpilot lanes · %.0f ms", r.milliseconds)
    }
}
