import Foundation

// Our lane as the blue ribbon (owner, 3/12/2026: "draw openpilot our lane as blue ribbon"). The band runs between openpilot's left and
// right lane lines of OUR lane (lane_lines 1 and 2, with lane_lines_prob); it is projected with the very geometry the openpilot lines
// use on the camera view (OpenpilotModel.project: the frame's focal length, the horizon's pitch, each point's height below the camera),
// and drawn by the existing RibbonRenderer (Tesla look: lane-width band, fade with distance, chevrons on a turn). Foundation only
// (tested with swiftc in ios/tests/oprib).
//
// Owner, 3/12/2026 (build 873 review): "why the blue ribbon not drawn all the way from the bottom ... do not ever stop drawing or waiting for
// high confidence". So: always lines 1 and 2 (both always exist in the output), no probability gating or fading, extrapolated down to the
// bottom row of the picture, held for `maxAge` when no new result comes, ending at the lead (ribbonStopsAtLead) or at the far end of the lines.

enum OPGeometry {
    // Camera pitch against the road from the horizon row (normalized, top-left): + when the horizon is below the middle.
    static func pitch(horizon: Double, focal: Double, width: Double, height: Double) -> Double { atan((horizon-0.5)*height/focal) }
    // A road point (x right, z ahead, height below the camera; m) on the picture, normalized (top-left); nil behind or too near.
    static func project(x: Double, z: Double, height h: Double, focal: Double, pitch: Double, width: Double, height ph: Double) -> (x: Double, y: Double)? {
        let c = cos(pitch), s = sin(pitch)
        let cy = h*c+z*s, cz = -h*s+z*c
        guard cz > 0.5 else { return nil }
        return ((width/2+focal*x/cz)/width, (ph/2+focal*cy/cz)/ph)
    }
}

struct OPLine {
    var x: [Double], z: [Double], h: [Double]   // right of the camera (m), ahead (m, increasing), height below the camera (m)
    var prob: Double
    func at(_ zq: Double) -> (x: Double, h: Double)? {
        guard x.count == z.count, z.count == h.count, z.count >= 2, let f = z.first, let l = z.last, zq >= f, zq <= l else { return nil }
        var i = 1
        while i < z.count-1 && z[i] < zq { i += 1 }
        let t = (zq-z[i-1])/max(z[i]-z[i-1], 1e-9)
        return (x[i-1]+(x[i]-x[i-1])*t, h[i-1]+(h[i]-h[i-1])*t)
    }
}

enum OpenpilotRibbon {
    static let samples = 40
    static let outputPoints = 32                // every edge is resampled to this many points (by picture row), so frames correspond for smoothing
    static let smoothTau = 0.2                  // s: exponential smoothing of every sampled point at display rate
    static let maxAge = 1.0                     // s: the last result is held at full strength this long, then cleared (no fade)
    static let ribbonStopsAtLead = true         // owner 3/12 (after 880): the ribbon ends at the car ahead (tip at the lead) and is not drawn at all without a lead

    static func strength(_ p: Double) -> Double { 1 }                                  // no probability gating
    static func freshness(age: Double) -> Double { age >= 0 && age <= maxAge ? 1 : 0 } // held, not faded

    // The car openpilot chose (OpenpilotModel.Lead): the ribbon ends at its distance and points at it (owner, 3/12/2026).
    struct LeadEnd: Equatable { var distance: Double, lateral: Double }
    static let tipMax = 4.0   // m: the ribbon narrows to its tip over at most this length, the tip being at the lead's distance
    static func tipLength(leadDistance d: Double) -> Double { max(0.5, min(tipMax, 0.3*(d-RibbonConst.startDistance))) }

    // One edge as picture pixels, near -> far, from `zs`; continued down in the picture (linear in image space from its first two points
    // inside the picture) to the bottom row. Returns the pixels and the distance of each (ground metres).
    static func edge(_ line: OPLine, zs: [Double], bottom: Double, _ px: (Double, Double, Double) -> RPt?) -> (pts: [RPt], dist: [Double]) {
        var pts: [RPt] = [], dist: [Double] = []
        pts.reserveCapacity(zs.count+1); dist.reserveCapacity(zs.count+1)
        for z in zs { if let a = line.at(z), let p = px(a.x, z, a.h), p.y <= bottom { pts.append(p); dist.append(z) } }
        if pts.count >= 2, pts[0].y < bottom - 0.5, pts[1].y < pts[0].y {
            let t = (bottom-pts[0].y)/(pts[1].y-pts[0].y)      // negative: towards the camera
            let b = RPt(x: pts[0].x+(pts[1].x-pts[0].x)*t, y: bottom)
            pts.insert(b, at: 0); dist.insert(max(0, dist[0]+(dist[1]-dist[0])*t), at: 0)
        }
        return (pts, dist)
    }

    // `chevronsWereOn`: the previous decision (hysteresis). Returns the shape (picture pixels of the frame), the strength (always 1) and the chevron decision.
    // `lead`: with ribbonStopsAtLead the ribbon runs to the lead (tip at its distance, sideways place clamped to our lane); nil: to the far end of the lines.
    static func build(left: OPLine, right: OPLine, focal: Double, horizon: Double, width: Double, height: Double,
                      chevronsWereOn: Bool, phase: Double, lead: LeadEnd? = nil, stopsAtLead: Bool = OpenpilotRibbon.ribbonStopsAtLead) -> (shape: RibbonShape, strength: Double, chevrons: Bool)? {
        guard focal > 0, width > 0, height > 0, left.z.count >= 2, right.z.count >= 2 else { return nil }
        if stopsAtLead && lead == nil { return nil } // no car ahead chosen: no ribbon
        let pitch = OPGeometry.pitch(horizon: horizon, focal: focal, width: width, height: height)
        func px(_ x: Double, _ z: Double, _ h: Double) -> RPt? {
            OPGeometry.project(x: x, z: z, height: h, focal: focal, pitch: pitch, width: width, height: height).map { RPt(x: $0.x*width, y: $0.y*height) }
        }
        // from the lines' own near end (the part below the picture is cut off by `edge`) to `top`
        let a = max(left.z[0], right.z[0], 0.6)
        var top = min(left.z[left.z.count-1], right.z[right.z.count-1])
        var leadD: Double?
        if stopsAtLead, let ld = lead, ld.distance.isFinite, ld.distance > a+0.5, ld.distance <= top {
            leadD = ld.distance; top = max(a+0.5, ld.distance-tipLength(leadDistance: ld.distance))
        }
        guard top > a else { return nil }
        var zs = [Double](); zs.reserveCapacity(samples)
        for i in 0..<samples { let u = Double(i)/Double(samples-1); zs.append(a+(top-a)*u*u*0.5+(top-a)*u*0.5) } // denser near the car
        let le = edge(left, zs: zs, bottom: height, px), re = edge(right, zs: zs, bottom: height, px)
        let n = min(le.pts.count, re.pts.count)
        guard n >= 2 else { return nil }
        // both edges share their sample rows; the bottom point of each sits on the bottom row
        let l = Array(le.pts.suffix(n)), r = Array(re.pts.suffix(n)), dist = Array(le.dist.suffix(n))
        let c = (0..<n).map { RPt(x: (l[$0].x+r[$0].x)/2, y: (l[$0].y+r[$0].y)/2) }
        // Turning: the centre's heading over its far half against its near half (the same 20 / 14 degree rule as the old path ribbon).
        var centreXZ: [(x: Double, z: Double)] = []
        for z in dist { if let pl = left.at(z), let pr = right.at(z) { centreXZ.append(((pl.x+pr.x)/2, z)) } }
        var turn = 0.0
        let m = centreXZ.count
        if m >= 6 {
            func heading(_ p: (x: Double, z: Double), _ q: (x: Double, z: Double)) -> Double { atan2(q.x-p.x, q.z-p.z) }
            turn = (heading(centreXZ[m/2], centreXZ[m-1]) - heading(centreXZ[0], centreXZ[m/2]))*180/Double.pi // + = turning right
        }
        let on = abs(turn) >= (chevronsWereOn ? RibbonConst.chevronOffDeg : RibbonConst.chevronOnDeg)
        var chev: [[RPt]] = [], chevDist: [Double] = []
        if on {
            let ego = centreXZ.map { RPt(x: $0.z+RibbonConst.camForward, y: -$0.x) } // ego frame: x forward, y left
            for anchor in ChevronRule.anchors(ego, phase: phase) {
                let d = anchor.p.x-RibbonConst.camForward
                guard d >= RibbonConst.startDistance, d <= min(top, RibbonConst.endDistance), let lh = left.at(d), let rh = right.at(d) else { continue }
                let poly = ChevronRule.chevron(anchor).compactMap { px(-$0.y, $0.x-RibbonConst.camForward, (lh.h+rh.h)/2) }
                if poly.count == 3 { chev.append(poly); chevDist.append(d) }
            }
        }
        let rs = (l: RibbonResample.edge(l, dist, outputPoints), r: RibbonResample.edge(r, dist, outputPoints), c: RibbonResample.edge(c, dist, outputPoints))
        var shape = RibbonShape(left: rs.l.pts, right: rs.r.pts, centre: rs.c.pts, chevrons: chev, turnDeg: turn, pathLengthM: dist.last ?? 0, distance: rs.l.dist, chevronDistance: chevDist)
        if let zl = leadD, let ld = lead, let pl = left.at(zl), let pr = right.at(zl) {
            let lat = max(pl.x, min(pr.x, ld.lateral)) // the tip stays inside our lane
            shape.leadTip = px(lat, zl, (pl.h+pr.h)/2)
            shape.pathLengthM = zl
        }
        return (shape, 1, on)
    }
}

// Resamples an edge (near -> far, picture row falling) to `k` points evenly spaced in picture rows; first and last points are kept exactly.
enum RibbonResample {
    static func edge(_ pts: [RPt], _ dist: [Double], _ k: Int) -> (pts: [RPt], dist: [Double]) {
        guard pts.count >= 2, pts.count == dist.count, k >= 2 else { return (pts, dist) }
        var op: [RPt] = [], od: [Double] = []
        op.reserveCapacity(k); od.reserveCapacity(k)
        let y0 = pts[0].y, y1 = pts[pts.count-1].y
        var j = 0
        for i in 0..<k {
            if i == k-1 { op.append(pts[pts.count-1]); od.append(dist[dist.count-1]); break }
            let y = y0+(y1-y0)*Double(i)/Double(k-1)
            while j < pts.count-2 && pts[j+1].y > y { j += 1 }   // rows fall with distance
            let d = pts[j+1].y-pts[j].y
            let t = abs(d) < 1e-9 ? 0 : max(0, min(1, (y-pts[j].y)/d))
            op.append(RPt(x: pts[j].x+(pts[j+1].x-pts[j].x)*t, y: y)); od.append(dist[j]+(dist[j+1]-dist[j])*t)
        }
        return (op, od)
    }
}

// Catmull-Rom through points as cubic Bezier segments (uniform, end points repeated): the curve passes through every point.
enum RibbonSpline {
    static func controls(count n: Int, at p: (Int) -> RPt, _ i: Int) -> (c1: RPt, c2: RPt) {
        let p0 = p(max(i-1, 0)), p1 = p(i), p2 = p(i+1), p3 = p(min(i+2, n-1))
        return (RPt(x: p1.x+(p2.x-p0.x)/6, y: p1.y+(p2.y-p0.y)/6), RPt(x: p2.x-(p3.x-p1.x)/6, y: p2.y-(p3.y-p1.y)/6))
    }
    // The curve at t (0...1) of segment i (tests).
    static func point(count n: Int, at p: (Int) -> RPt, _ i: Int, _ t: Double) -> RPt {
        let a = p(i), b = p(i+1), c = controls(count: n, at: p, i), u = 1-t
        func f(_ q0: Double, _ q1: Double, _ q2: Double, _ q3: Double) -> Double { u*u*u*q0+3*u*u*t*q1+3*u*t*t*q2+t*t*t*q3 }
        return RPt(x: f(a.x, c.c1.x, c.c2.x, b.x), y: f(a.y, c.c1.y, c.c2.y, b.y))
    }
}

// Display-rate motion: the shown ribbon chases the latest openpilot result (about 10 Hz) with an exponential smoother on every sampled point,
// so it neither jumps nor stutters. In place after the first result: no allocation per display frame. The bottom stays on the bottom row.
struct RibbonMotion {
    private(set) var shape: RibbonShape?
    private var target: RibbonShape?
    mutating func set(target t: RibbonShape) {
        target = t
        if var s = shape, s.left.count == t.left.count, s.right.count == t.right.count, s.centre.count == t.centre.count {
            s.chevrons = t.chevrons; s.chevronDistance = t.chevronDistance; s.distance = t.distance; s.turnDeg = t.turnDeg; s.pathLengthM = t.pathLengthM
            if t.leadTip == nil { s.leadTip = nil } else if s.leadTip == nil { s.leadTip = t.leadTip }
            shape = s
        } else { shape = t }
    }
    mutating func clear() { shape = nil; target = nil }
    // Moves `dt` s towards the target; returns true while it is still moving noticeably (the caller may stop its display link when false).
    @discardableResult
    mutating func step(dt: Double, tau: Double = OpenpilotRibbon.smoothTau) -> Bool {
        guard let t = target, shape != nil else { return false }
        let a = dt <= 0 ? 0 : 1-exp(-dt/max(tau, 1e-3))
        var moving = 0.0
        func chase(_ cur: inout [RPt], _ tg: [RPt]) {
            for i in 0..<cur.count {
                let dx = (tg[i].x-cur[i].x), dy = (tg[i].y-cur[i].y)
                cur[i].x += dx*a; cur[i].y += dy*a; moving = max(moving, abs(dx)+abs(dy))
            }
        }
        chase(&shape!.left, t.left); chase(&shape!.right, t.right); chase(&shape!.centre, t.centre)
        if let tt = t.leadTip, let ct = shape!.leadTip {
            let dx = tt.x-ct.x, dy = tt.y-ct.y
            shape!.leadTip = RPt(x: ct.x+dx*a, y: ct.y+dy*a); moving = max(moving, abs(dx)+abs(dy))
        }
        return moving > 0.05
    }
}
