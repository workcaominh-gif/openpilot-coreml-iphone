# Reference copy of the openpilot hidden-state collision head (negative result). It imports private helper modules
# (vn_finetune, recall_eval) that are not in this repo, so it is NOT runnable here; it documents the model and loss.
# See docs/op_head_notes.md and the README.
"""Op-head: a small causal GRU over 16 openpilot hidden-state frames (8 fps) -> one risk logit, distilled from kd_vn.

  python head.py train --epochs 40            # chooses the epoch on VN val only
  python head.py eval                         # VN test, head vs teacher kd_vn on identical windows (test never used to choose)
  python head.py export                       # Core ML fp16 + parity + latency

Loss = BCE(student, p_teacher) + 0.4 * BCE(student, hard label) on windows that have a hard label.
Why soft-target BCE at T=1: it is the Bernoulli KL to kd_vn's own risk, so the head's probability stays on the same
scale and the app thresholds (warn 0.90, danger 0.971) keep their meaning. Hard labels (vn_finetune rule: "yes" when the
window ends within 1.5 s before the event, "no" at 2.5 s or more before it or in normal clips, gap unlabelled; near-miss
treated as positive = vn_finetune --near-miss positive, UNVERIFIED which setting kd_vn used) add the ground truth.
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import os
DATA = Path(os.environ.get("OP_HEAD_DATA", "data/op_head")); FEAT = DATA / "feat"; RUN = DATA / "run_gru"
VN = DATA / "vn-finetune"; FR = 16; WINDOW, SAFE = 1.5, 2.5; KD_W, BCE_W = 1.0, 0.4
THR = {"warn": 0.90, "danger": 0.9710154145956036}


class Head(nn.Module):
    def __init__(self, d_in=512, d=192, layers=2):
        super().__init__()
        self.norm = nn.LayerNorm(d_in); self.proj = nn.Linear(d_in, d)
        self.gru = nn.GRU(d, d, layers, batch_first=True, dropout=0.1 if layers > 1 else 0)
        self.out = nn.Linear(d, 1)
    def forward(self, x):  # [B,16,512] oldest first
        h, _ = self.gru(F.gelu(self.proj(self.norm(x)))); return self.out(h[:, -1]).squeeze(-1)


class THead(nn.Module):
    """2-layer causal transformer over the 16 frames (<= 2 M params)."""
    def __init__(self, d_in=512, d=256, layers=2, heads=4):
        super().__init__()
        self.norm = nn.LayerNorm(d_in); self.proj = nn.Linear(d_in, d); self.pos = nn.Parameter(torch.zeros(1, FR, d))
        self.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, heads, 2 * d, 0.1, batch_first=True, norm_first=True, activation="gelu"), layers)
        self.ln = nn.LayerNorm(d); self.out = nn.Linear(d, 1)
        self.register_buffer("mask", torch.triu(torch.full((FR, FR), float("-inf")), 1))
    def forward(self, x):
        h = self.enc(self.proj(self.norm(x)) + self.pos, mask=self.mask); return self.out(self.ln(h[:, -1])).squeeze(-1)


ARCH = {"gru": Head, "tf": THead}


def load_clips(part, sl=slice(1064, 1576)):
    clips = []
    for f in sorted(FEAT.glob("*.npz")):
        if ".tmp" in f.name: continue
        z = np.load(f, allow_pickle=True)
        if str(z["split"]) != part: continue
        clips.append(dict(id=f.stem, cls=str(z["cls"]), idx=z["idx"], times=z["times"], fps=float(z["fps"]), ends=z["ends"], teacher=z["teacher"], feat=z["feat"][:, sl], r3=z["r3"] if "r3" in z.files else np.zeros(0)))
    return clips


def windows(clips):
    for c in clips: assert np.isfinite(c["teacher"]).all(), f"non-finite teacher logit in {c['id']}"
    X, T, Y, M, meta = [], [], [], [], []
    for c in clips:
        for e, tl in zip(c["ends"], c["teacher"]):
            X.append(c["feat"][e - FR + 1:e + 1].astype(np.float16)); T.append(tl)
            t = c["times"][e]
            if c["cls"] == "normal": y, m = 0.0, 1.0
            elif t >= -WINDOW: y, m = 1.0, 1.0
            elif t <= -SAFE: y, m = 0.0, 1.0
            else: y, m = 0.0, 0.0
            Y.append(y); M.append(m); meta.append((c["id"], int(e), float(c["idx"][e] / c["fps"]), float(t)))
    return torch.tensor(np.stack(X)), torch.tensor(np.array(T, np.float32)), torch.tensor(np.array(Y, np.float32)), torch.tensor(np.array(M, np.float32)), meta


def loss_fn(z, tl, y, m):
    kd = F.binary_cross_entropy_with_logits(z, torch.sigmoid(tl))
    bce = (F.binary_cross_entropy_with_logits(z, y, reduction="none") * m).sum() / m.sum().clamp(min=1)
    return KD_W * kd + BCE_W * bce, kd.item(), bce.item()


def pred(model, x, bs=2048):
    with torch.no_grad(): return torch.cat([model(x[i:i + bs].float()) for i in range(0, len(x), bs)])


def val_ap(model, vx, vy, vm):
    from sklearn.metrics import average_precision_score
    p = torch.sigmoid(pred(model, vx)).numpy()
    k = vm.numpy() > 0
    return float(average_precision_score(vy.numpy()[k], p[k])) if 0 < vy.numpy()[k].sum() < k.sum() else float("nan")


def train(a):
    torch.manual_seed(0); RUN.mkdir(parents=True, exist_ok=True)
    tx, tt, ty, tm, _ = windows(load_clips("train")); vx, vt, vy, vm, _ = windows(load_clips("val"))
    model = ARCH[a.arch](); n = sum(p.numel() for p in model.parameters()); print("params", n, "train windows", len(tx), "val windows", len(vx))
    opt = torch.optim.AdamW(model.parameters(), 2e-3, weight_decay=0.05); best = (-1e9, 0, 0); hist = []
    for ep in range(1, a.epochs + 1):
        model.train(); perm = torch.randperm(len(tx))
        for s in range(0, len(tx), 128):
            i = perm[s:s + 128]; x = tx[i].float()
            l, kd, b = loss_fn(model(x), tt[i], ty[i], tm[i]); opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(model.parameters(), 5); opt.step()
        model.eval()
        vz = pred(model, vx); vl = loss_fn(vz, vt, vy, vm)[0].item(); corr = float(np.corrcoef(vz.numpy(), vt.numpy())[0, 1])
        ap = val_ap(model, vx, vy, vm); hist.append(dict(epoch=ep, train_loss=l.item(), val_loss=vl, val_AP=ap, val_corr_logit=corr))
        score = ap if ap == ap else -vl   # epoch chosen on VN val AP (val loss if AP undefined)
        if score > best[0]: best = (score, ep, corr); torch.save(model.state_dict(), RUN / "head.pt")
        if ep % 5 == 0 or ep == 1: print(hist[-1], flush=True)
    json.dump(dict(arch=a.arch, params=n, best_epoch=best[1], best_val_corr_logit=best[2], history=hist, train_windows=len(tx), val_windows=len(vx)), open(RUN / "train.json", "w"), indent=1)
    print("best epoch (VN val)", best[1])


def onsets(times, risk, thr):
    k = np.where(risk >= thr)[0]; return float(times[k[0]]) if len(k) else None


BUDGETS = (0.5, 1.0, 2.0)


def alert_count(z, thr):  # alerts in one clip: first window >= thr, or a rising crossing
    ab = z >= thr; return int(ab[0]) + int((ab[1:] & ~ab[:-1]).sum()) if len(ab) else 0


def val_thresholds(zs_by_clip, hours):
    """Smallest logit threshold whose alerts/h on VN VAL normal clips is <= budget (windows every 0.25 s)."""
    allz = np.concatenate(list(zs_by_clip.values())); cand = np.unique(np.r_[np.quantile(allz, np.linspace(0, 1, 2000)), allz.max() + 1e-6])
    cnt = np.array([sum(alert_count(z, t) for z in zs_by_clip.values()) for t in cand]); out = {}
    for b in BUDGETS: out[b] = float(cand[np.argmax(cnt <= b * hours)])
    return out


def apply_thr(thr, test_by_clip, normal_ids, hours, events):
    """events: id -> (E, A, times, z). Realised FA/h on test normals, event recall and lead at the fixed val threshold."""
    fa = sum(alert_count(test_by_clip[i], thr) for i in normal_ids); leads = []
    for E, A, t, z in events.values():
        lo = max(A - 1.0, 0.0) if A is not None else 0.0
        m = (t >= lo - 1e-9) & (t < E - 1e-9); hit = np.where(z[m] >= thr)[0]
        leads.append(E - t[m][hit[0]] if len(hit) else None)
    w = [l for l in leads if l is not None]; n = max(len(leads), 1)
    return dict(threshold_prob=float(1 / (1 + np.exp(-thr))), test_alerts=fa, test_fa_per_hour=fa / max(hours, 1e-9), recall=len(w) / n,
                **{f"recall_ge{x}s": sum(l >= x - 1e-9 for l in w) / n for x in (0.5, 1.0, 2.0)}, median_lead_s=float(np.median(w)) if w else None, n_events=len(leads))


def val_threshold_eval(models, clips, man, alerts):
    """Thresholds chosen on val normals (head/kd_vn; R3 has no val scores, so it is oracle-only), applied to test."""
    vclips = [c for c in load_clips("val") if c["cls"] == "normal"]; VX, VT, _, _, vmeta = windows(vclips)
    vz = {"head": pred(models["head"], VX).numpy(), "kd_vn": VT.numpy()}; res = {}
    vh = sum(len(c["ends"]) for c in vclips) * 0.25 / 3600
    tmeta = {}
    for name, z in models["_test"].items():
        by_clip = {}; ev = {}
        for c in clips:
            ix = [i for i, m in enumerate(models["_meta"]) if m[0] == c["id"]]; by_clip[c["id"]] = z[ix]
            if c["cls"] != "normal": ev[c["id"]] = (float(man[c["id"]]["event_time"]), alerts.get(c["id"]), np.array([models["_meta"][i][2] for i in ix]), z[ix])
        nid = [c["id"] for c in clips if c["cls"] == "normal"]; th = sum(len(by_clip[i]) for i in nid) * 0.25 / 3600
        if name in vz:
            vby = {}
            for c in vclips: vby[c["id"]] = vz[name][[i for i, m in enumerate(vmeta) if m[0] == c["id"]]]
            thr = val_thresholds(vby, vh)
            res[name] = dict(val_normal_hours=vh, test_normal_hours=th, thresholds_from="VN val normals", budgets={str(b): apply_thr(thr[b], by_clip, nid, th, ev) for b in BUDGETS})
        else:  # oracle: threshold tuned on the test normals themselves
            thr = val_thresholds({i: by_clip[i] for i in nid}, th)
            res[name + "_ORACLE_test_tuned"] = dict(test_normal_hours=th, budgets={str(b): apply_thr(thr[b], by_clip, nid, th, ev) for b in BUDGETS})
    return res


def evaluate(a):
    import vn_finetune as V, recall_eval as R
    model = ARCH[a.arch](); model.load_state_dict(torch.load(RUN / "head.pt")); model.eval()
    clips = load_clips("test"); man = {m["clip"]: m for m in (json.loads(l) for l in open(VN / "manifest.jsonl") if l.strip())}
    alerts = {r["clip"]: r.get("time_of_alert") for r in (json.loads(l) for l in open(VN / "alert_labels_2026-11-28.jsonl") if l.strip())}
    X, T, Y, M, meta = windows(clips)
    zs = pred(model, X).numpy()
    sc = {"head": zs, "kd_vn": T.numpy()}
    r3 = np.concatenate([c["r3"] for c in clips]) if clips else np.zeros(0)
    if len(r3) == len(zs):
        p = np.clip(r3.astype(np.float64), 1e-6, 1 - 1e-6); sc["R3"] = np.log(p / (1 - p))
    out = dict(arch=a.arch, test_clips=len(clips), windows=len(X), models={})
    cl = [dict(id=c["id"], cls=c["cls"]) for c in clips]
    keys = np.array([m[0] for m in meta]); es = np.array([m[2] * 8 for m in meta])   # window end in 8 fps units (clip time)
    metaR = {c["id"]: dict(cls=c["cls"], E=float(man[c["id"]]["event_time"]) if c["cls"] != "normal" else None, A=alerts.get(c["id"])) for c in clips}
    by = R.clip_index(keys, es); events = [k for k, v in metaR.items() if v["cls"] != "normal"]
    hit = {k: R.HITMAP.get(man[k].get("hit", ""), "other") for k in events}
    groups = R.make_groups(metaR, hit, events)
    for name, z in sc.items():
        s = {}
        for c in clips:
            ix = np.array([i for i, m in enumerate(meta) if m[0] == c["id"]]); s[c["id"]] = (np.array([meta[i][3] for i in ix]), 1 / (1 + np.exp(-z[ix])))
        out["models"][name] = dict(sep=V.separation(s, cl, ("crash", "near_miss"), ("normal",)), crash_sep=V.separation(s, cl, ("crash",), ("normal",)),
                                   recall=R.analyse(metaR, by, es, z.astype(np.float64), groups, nboot=200))
    d = np.abs(1 / (1 + np.exp(-zs)) - 1 / (1 + np.exp(-T.numpy())))
    out["agreement"] = dict(abs_dRisk_median=float(np.median(d)), abs_dRisk_p95=float(np.percentile(d, 95)), corr_logit=float(np.corrcoef(zs, T.numpy())[0, 1]))
    on = {}
    for nm, thr in THR.items():
        diffs, both, only_t, only_h = [], 0, 0, 0
        for c in clips:
            if c["cls"] == "normal": continue
            ix = [i for i, m in enumerate(meta) if m[0] == c["id"]]; t = np.array([meta[i][3] for i in ix])
            a1, a2 = onsets(t, 1 / (1 + np.exp(-zs[ix])), thr), onsets(t, 1 / (1 + np.exp(-T.numpy()[ix])), thr)
            if a1 is not None and a2 is not None: diffs.append(abs(a1 - a2)); both += 1
            elif a2 is not None: only_t += 1
            elif a1 is not None: only_h += 1
        on[nm] = dict(both=both, teacher_only=only_t, head_only=only_h, median_abs_onset_diff_s=float(np.median(diffs)) if diffs else None)
    out["onset_agreement"] = on
    out["val_thresholds"] = val_threshold_eval(dict(head=model, _test={k: v for k, v in sc.items()}, _meta=meta), clips, man, alerts)
    out["note"] = "Everything on a 0.25 s window grid (normal clips stride 2; app runs FCW every 0.125 s, so FA/h here are at 0.25 s). analyse() blocks are test-tuned = ORACLE; val_thresholds is the headline. VN test normals are ~0.6 h: 0.5 and 1 FA/h cannot be resolved there."
    for nm, r in out["val_thresholds"].items(): print("VAL-THR", nm, {b: (round(d["test_fa_per_hour"], 2), round(d["recall"], 3), d["median_lead_s"]) for b, d in r["budgets"].items()})
    json.dump(out, open(RUN / "eval_full.json", "w"), indent=1)
    print(json.dumps({k: out[k] for k in ("test_clips", "windows", "agreement", "onset_agreement")}, indent=1))
    for name in sc:
        m = out["models"][name]; print(name, "sep AP", m["sep"]["AP"], "crash AP", m["crash_sep"]["AP"])
        print("  normal clips", m["recall"]["n_normal_clips"], "normal hours", round(m["recall"]["normal_hours"], 3))
        for b in ("0.5", "1.0", "2.0"):
            g = m["recall"]["budgets"][b]["groups"]["all"]; print("  FA/h", b, {k: g[k] for k in ("n", "recall", "recall_ge0.5s", "recall_ge1.0s", "recall_ge2.0s", "median_lead_s")})
        for grp in ("crash", "near_miss", "hit_motorbike"):
            g = m["recall"]["budgets"]["1.0"]["groups"].get(grp)
            if g: print("  1 FA/h", grp, g["n"], g["recall"])


def export(a):
    import coremltools as ct, time
    model = ARCH[a.arch](); model.load_state_dict(torch.load(RUN / "head.pt")); model.eval()
    ex = torch.randn(1, FR, 512) * 0.05; tr = torch.jit.trace(model, ex)
    ml = ct.convert(tr, inputs=[ct.TensorType(name="features", shape=(1, FR, 512))], outputs=[ct.TensorType(name="risk_logit")],
                    compute_precision=ct.precision.FLOAT16, minimum_deployment_target=ct.target.iOS17, convert_to="mlprogram")
    ml.save(str(RUN / "FCWOpHead.mlpackage")); X = windows(load_clips("val"))[0][:200].float()
    ref = pred(model, X).numpy()
    got = np.array([float(np.asarray(ml.predict({"features": x[None].numpy()})["risk_logit"]).reshape(-1)[0]) for x in X])
    dp = np.abs(1 / (1 + np.exp(-ref)) - 1 / (1 + np.exp(-got)))
    t = time.time()
    for x in X[:100]: ml.predict({"features": x[None].numpy()})
    res = dict(max_abs_dRisk=float(dp.max()), mean_abs_dRisk=float(dp.mean()), max_abs_dLogit=float(np.abs(ref - got).max()), ms_per_call_python_mac=(time.time() - t) * 10)
    json.dump(res, open(RUN / "export.json", "w"), indent=1); print(res)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["train", "eval", "export"]); ap.add_argument("--epochs", type=int, default=40); ap.add_argument("--arch", default="gru")
    a = ap.parse_args(); RUN = DATA / f"run_{a.arch}"; {"train": train, "eval": evaluate, "export": export}[a.cmd](a)
