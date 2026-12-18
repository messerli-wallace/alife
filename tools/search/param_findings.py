"""param_findings.py STATE.json [STATE.json ...]: which world parameters go with good / dead worlds."""
import json, sys, math
import numpy as np
rows = []
for path in sys.argv[1:]:
    tag = path
    s = json.load(open(path))
    for w in s["worlds"]:
        st = w.get("stats") or {}
        fate = w.get("fate") or ""
        rows.append(dict(tag=tag, id=w["id"], p=w["params"], score=w.get("score"), fate=fate,
                         pop=st.get("pop", 0) or 0, swim=st.get("swimmers", 0) or 0, tad=st.get("tadpoles", 0) or 0))
print("worlds", len(rows))
from collections import Counter
print("fates", Counter(r["fate"].split()[0] if r["fate"] else "none" for r in rows).most_common())
dead = [r for r in rows if r["score"] is None]
alive = [r for r in rows if r["score"] is not None]
print("dead/failed", len(dead), "scored", len(alive))
sc = np.array([r["score"] for r in alive])
top = [r for r in alive if r["score"] >= np.percentile(sc, 85)]
keys = sorted({k for r in rows for k in r["p"]})
out = []
for k in keys:
    def vals(rs):
        v = []
        for r in rs:
            x = r["p"].get(k)
            try:
                v.append(float(x))
            except (TypeError, ValueError):
                pass
        return np.array(v)
    a, d, t = vals(alive), vals(dead), vals(top)
    if len(a) < 20 or len(t) < 5:
        continue
    allv = np.r_[a, d] if len(d) else a
    lo, hi = np.percentile(allv, 5), np.percentile(allv, 95)
    if hi - lo < 1e-12:
        continue
    pos = lambda v: (np.median(v) - lo) / (hi - lo)
    # death rate in the low and high third of the range
    th1, th2 = np.percentile(allv, 33), np.percentile(allv, 67)
    def drate(cond):
        nd = sum(1 for r in dead if k in r["p"] and cond(float(r["p"][k])))
        na = sum(1 for r in alive if k in r["p"] and cond(float(r["p"][k])))
        return nd / max(1, nd + na)
    out.append((k, pos(t), pos(a), pos(d) if len(d) else float("nan"), drate(lambda x: x <= th1), drate(lambda x: x >= th2),
                float(np.median(t)), lo, hi, float(np.corrcoef(a, sc[:len(a)])[0, 1]) if len(a) == len(sc) else float("nan")))
out.sort(key=lambda r: -abs(r[1] - r[2]))
print(f"{'param':16s} {'top':>5s} {'alive':>5s} {'dead':>5s} {'die@lo':>6s} {'die@hi':>6s} {'top_med':>10s} {'range':>22s} {'corr':>5s}")
for k, pt, pa, pd, dl, dh, med, lo, hi, cr in out:
    print(f"{k:16s} {pt:5.2f} {pa:5.2f} {pd:5.2f} {dl:6.2f} {dh:6.2f} {med:10.4g} {lo:10.4g}-{hi:<10.4g} {cr:5.2f}")
# poop specifically
print("\nPOOP")
for name, cond in (("off", lambda p: float(p.get("poop", 0) or 0) == 0), ("on", lambda p: float(p.get("poop", 0) or 0) > 0)):
    rs = [r for r in rows if "poop" in r["p"] and cond(r["p"])]
    al = [r for r in rs if r["score"] is not None]
    print(name, "n", len(rs), "alive%", round(100 * len(al) / max(1, len(rs))), "mean score", round(np.mean([r["score"] for r in al]), 3) if al else "-",
          "top15%", sum(1 for r in al if r["score"] >= np.percentile(sc, 85)))
for ch in (-1, -2):
    rs = [r for r in rows if float(r["p"].get("poop", 0) or 0) > 0 and int(float(r["p"].get("poop-ch", -1))) == ch]
    al = [r for r in rs if r["score"] is not None]
    print("poop-ch", ch, "n", len(rs), "alive%", round(100 * len(al) / max(1, len(rs))), "mean", round(np.mean([r["score"] for r in al]), 3) if al else "-")
print("\nSWIMMERS top: ", sorted(((r["swim"], r["tag"], r["id"]) for r in alive), reverse=True)[:8])
print("TADPOLE worlds:", [(r["tag"], r["id"], r["tad"]) for r in alive if r["tad"] > 0])
