"""Honest earthquake baseline: how much can recent quake activity tell us about the
next 14 days? Compares simple models on years the model never saw.

    python scripts/quakes_model.py            # all zones
    python scripts/quakes_model.py socal

Needs data/quakes/<zone>.csv.gz from quakes_pull.py. Writes
data/exports/quakes/model_validation.json.

Question asked for every day D: "will at least one quake of magnitude >= target_mag
happen anywhere in this zone in the next 14 days?"  Every feature only uses quakes
BEFORE day D. Models:
  climatology              the long-run average chance (the thing to beat)
  clustering               recent activity (aftershock-style: Omori-weighted counts)
  clustering_plus_b_value  same + the Gutenberg-Richter b-value (leader's hypothesis)
Years: train 2000-2015, pick the alert threshold on 2016-2018, report on 2019+ ONCE.
Training windows within 14 days of a split are dropped (their answers peek across it).

Caveats printed in the JSON: windows overlap (so there are fewer independent tests than
rows); USGS only records small quakes completely in some regions (feat_mag is set per zone).
"""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import rankdata

H = 14                              # forecast window in days
TRAIN_END, VALID_END = 2015, 2018   # last year of train / validation (test = after)
OMORI_P, OMORI_C, ALPHA = 1.1, 0.05, 0.8   # generic aftershock constants, NOT fitted to test
ALERT_TOP_SHARE = 0.10              # alert on the top 10% highest-probability days
ZONES = {
    "socal":    dict(name="Southern California", target_mag=4.5, feat_mag=2.0, center=[-118.0, 34.5]),
    "japan":    dict(name="Central / NE Japan", target_mag=5.5, feat_mag=4.5, center=[139.5, 37.5]),
    "ne_india": dict(name="NE India / Indo-Burma", target_mag=5.5, feat_mag=4.0, center=[92.0, 25.25]),
}
FEATS = ["omori", "n14", "n90", "maxm7"]


def load(zone):
    df = pd.read_csv(Path("data/quakes") / f"{zone}.csv.gz")
    ts = pd.to_datetime(df["time"], utc=True)
    t = ((ts - pd.Timestamp("1970-01-01", tz="UTC")) / pd.Timedelta(days=1)).to_numpy()
    o = np.argsort(t)
    meta = Path("data/quakes") / f"{zone}.meta.json"
    through = json.loads(meta.read_text())["pulled_through"] if meta.exists() else ts.max().strftime("%Y-%m-%d")
    end_day = (pd.Timestamp(through, tz="UTC") - pd.Timestamp("1970-01-01", tz="UTC")).days
    return t[o], df["mag"].to_numpy(float)[o], end_day


def features(t, m, days, feat_mag):
    """One row per day in `days`, using only quakes strictly before that day."""
    s = m >= feat_mag
    ts, ms = t[s], m[s]
    out = np.full((len(days), 5), np.nan)
    for i, d in enumerate(days):
        lo, hi = np.searchsorted(ts, d - 90), np.searchsorted(ts, d, side="left")
        age = d - ts[lo:hi]
        mm = ms[lo:hi]
        out[i, 0] = np.log1p(np.sum(10 ** (ALPHA * (mm - feat_mag)) / (age + OMORI_C) ** OMORI_P))
        out[i, 1] = np.log1p(np.sum(age <= 14))
        out[i, 2] = np.log1p(hi - lo)
        r = mm[age <= 7]
        out[i, 3] = r.max() if len(r) else feat_mag - 1
        if hi - lo >= 50:   # Aki b-value (needs enough quakes to mean anything)
            out[i, 4] = np.log10(np.e) / (mm.mean() - (feat_mag - 0.05))
    return out


def labels(t, m, days, target_mag):
    tt = t[m >= target_mag]
    return (np.searchsorted(tt, days + H, side="left") - np.searchsorted(tt, days, side="left") > 0).astype(float)


def fit_logit(X, y, l2=1.0):
    n, k = X.shape
    Xb = np.column_stack([np.ones(n), X])

    def f(w):
        z = Xb @ w
        loss = np.sum(np.logaddexp(0, z) - y * z) / n + 0.5 * l2 * np.sum(w[1:] ** 2) / n
        g = Xb.T @ (1 / (1 + np.exp(-z)) - y) / n
        g[1:] += l2 * w[1:] / n
        return loss, g

    return minimize(f, np.zeros(k + 1), jac=True, method="L-BFGS-B").x


def predict(w, X):
    return 1 / (1 + np.exp(-(w[0] + X @ w[1:])))


def auc(y, p):
    pos = y == 1
    if pos.sum() == 0 or (~pos).sum() == 0:
        return None
    r = rankdata(p)
    return float((r[pos].sum() - pos.sum() * (pos.sum() + 1) / 2) / (pos.sum() * (~pos).sum()))


def brier(y, p):
    return float(np.mean((p - y) ** 2))


def logloss(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def run_zone(zone):
    cfg = ZONES[zone]
    t, m, end_day = load(zone)
    first = int((pd.Timestamp("2000-04-01", tz="UTC") - pd.Timestamp("1970-01-01", tz="UTC")).days)
    days = np.arange(first, end_day - H + 1, dtype=float)
    years = pd.to_datetime(days, unit="D").year.to_numpy()
    y = labels(t, m, days, cfg["target_mag"])
    X = features(t, m, days, cfg["feat_mag"])
    b_ok = bool(np.isfinite(X[years <= TRAIN_END, 4]).any())
    b_med = np.nanmedian(X[years <= TRAIN_END, 4]) if b_ok else 0.0
    X[:, 4] = np.where(np.isnan(X[:, 4]), b_med, X[:, 4])

    boundary = lambda yr: (pd.Timestamp(f"{yr + 1}-01-01") - pd.Timestamp("1970-01-01")).days
    tr = (years <= TRAIN_END) & (days < boundary(TRAIN_END) - H)
    va = (years > TRAIN_END) & (years <= VALID_END) & (days < boundary(VALID_END) - H)
    te = years > VALID_END
    base = float(y[tr].mean())

    def models_for(cols, fit_mask):
        mu, sd = X[fit_mask][:, cols].mean(0), X[fit_mask][:, cols].std(0) + 1e-9
        w = fit_logit((X[fit_mask][:, cols] - mu) / sd, y[fit_mask])
        return lambda mask: predict(w, (X[mask][:, cols] - mu) / sd), (w, mu, sd, cols)

    pred = {"climatology": lambda mask: np.full(mask.sum(), base)}
    pred["clustering"], fitC = models_for([0, 1, 2, 3], tr)
    if b_ok:
        pred["clustering_plus_b_value"], fitB = models_for([0, 1, 2, 3, 4], tr)

    # months for a block bootstrap (windows overlap, so resample whole months)
    mon = pd.to_datetime(days[te], unit="D").to_period("M").astype(str).to_numpy()
    um, inv = np.unique(mon, return_inverse=True)
    pc = pred["climatology"](te)
    res = {}
    rng = np.random.default_rng(0)
    for name, fn in pred.items():
        pv, pt = fn(va), fn(te)
        bs, bc = brier(y[te], pt), brier(y[te], pc)
        sum_m = np.bincount(inv, (pt - y[te]) ** 2); sum_c = np.bincount(inv, (pc - y[te]) ** 2)
        boots = []
        for _ in range(1000):
            idx = rng.integers(0, len(um), len(um))
            boots.append(1 - sum_m[idx].sum() / sum_c[idx].sum())
        r = dict(brier=round(bs, 4), log_loss=round(logloss(y[te], pt), 4), auc=auc(y[te], pt),
                 brier_skill_vs_climatology=round(1 - bs / bc, 4),
                 skill_ci95=[round(float(np.percentile(boots, 2.5)), 4), round(float(np.percentile(boots, 97.5)), 4)])
        if name != "climatology":
            thr = float(np.quantile(pv, 1 - ALERT_TOP_SHARE))   # chosen on validation only
            fl = pt >= thr
            r["alert_rule"] = f"alert when probability >= {thr:.3f} (top {int(ALERT_TOP_SHARE * 100)}% of validation days)"
            r["share_of_test_days_alerted"] = round(float(fl.mean()), 3)
            r["precision"] = round(float(y[te][fl].mean()), 3) if fl.any() else None
            r["recall"] = round(float(y[te][fl].sum() / max(y[te].sum(), 1)), 3)
            r["lift_vs_random"] = round(r["precision"] / y[te].mean(), 2) if r["precision"] and y[te].mean() > 0 else None
            q = np.quantile(pt, np.linspace(0, 1, 11)); q[-1] += 1e-9
            b = np.digitize(pt, q[1:-1])
            r["reliability_deciles"] = [dict(mean_predicted=round(float(pt[b == k].mean()), 3),
                                             observed=round(float(y[te][b == k].mean()), 3), n=int((b == k).sum()))
                                        for k in range(10) if (b == k).any()]
        res[name] = r

    # today's forecast: refit on every labelled day, then use quakes up to now
    today = float((pd.Timestamp.now(tz="UTC") - pd.Timestamp("1970-01-01", tz="UTC")) / pd.Timedelta(days=1))
    xn = features(t, m, np.array([today]), cfg["feat_mag"])
    allm = np.ones(len(days), bool)
    _, (w, mu, sd, cols) = models_for([0, 1, 2, 3], allm)
    p_now = float(predict(w, (xn[:, cols] - mu) / sd)[0])
    n_pos_test = int(y[te].sum())
    notes = [f"{int(y[te].sum())} of {int(te.sum())} test windows contained a target quake; windows overlap, so independent evidence is much smaller.",
             "Probabilities are from a clustering (aftershock-style) model. They are not predictions of a specific quake."]
    if not b_ok:
        notes.append("b-value could not be computed: fewer than 50 quakes per 90 days above the feature magnitude.")
    if n_pos_test < 30:
        notes.append("WARNING: very few positive test windows; treat every metric here as unreliable.")
    if zone != "socal":
        notes.append("USGS records small quakes completely only above about M4 here, so b-value and micro-quake features are weak.")
    return dict(region_id=zone, name=cfg["name"], center=cfg["center"],
                target=f"at least one M>={cfg['target_mag']} quake in the zone within {H} days",
                feature_min_magnitude=cfg["feat_mag"], catalog_through=pd.to_datetime(end_day, unit="D").strftime("%Y-%m-%d"),
                windows=dict(train=int(tr.sum()), validation=int(va.sum()), test=int(te.sum())),
                base_rate=dict(train=round(base, 4), test=round(float(y[te].mean()), 4)),
                models=res,
                current_forecast=dict(as_of=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%MZ"), probability_pct=round(100 * p_now, 1), climatology_pct=round(100 * base, 1),
                                      note="experimental; compare with climatology and the test skill above"),
                notes=notes)


if __name__ == "__main__":
    zones = sys.argv[1:] or list(ZONES)
    out = dict(sample=False, experimental=True, generated_at=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
               disclaimer="Experimental activity-based forecast. Earthquakes cannot be predicted; do not use for safety decisions.",
               regions=[])
    for z in zones:
        r = run_zone(z)
        out["regions"].append(r)
        print(f"\n=== {z}: target {r['target']} | test base rate {r['base_rate']['test']}")
        for n, v in r["models"].items():
            extra = f" precision {v.get('precision')} recall {v.get('recall')} lift {v.get('lift_vs_random')}" if "precision" in v else ""
            print(f"  {n:24s} Brier skill {v['brier_skill_vs_climatology']:+.3f} (95% CI {v['skill_ci95']}) AUC {v['auc']}{extra}")
        for n in r["notes"]:
            print("  note:", n)
    p = Path("data/exports/quakes"); p.mkdir(parents=True, exist_ok=True)
    def clean(o):
        if isinstance(o, dict):
            return {k: clean(v) for k, v in o.items()}
        if isinstance(o, list):
            return [clean(v) for v in o]
        if isinstance(o, float) and not np.isfinite(o):
            return None
        return o
    (p / "model_validation.json").write_text(json.dumps(clean(out), indent=1, allow_nan=False))
    print("\nwrote", p / "model_validation.json")
