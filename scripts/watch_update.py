"""Tsunami-watch readiness tiers for the 24 watch zones (static JSON, run by GitHub Actions).

Writes final/watch.json, final/tier_changes.json, final/flag_ledger.json.
Tiers: 0 Quiet, 1 Standby, 2 Active Watch, 3 Official Bulletin (PTWC/NTWC feed only).
Research / readiness tool. Not a warning system. Always follow official bulletins.
"""
import json, math, os, re, sys, time, urllib.parse, urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
ZONES = json.load(open(HERE / "watch_zones.json"))
OUT = Path(os.environ.get("WATCH_OUT", "final"))
FDSN = "https://earthquake.usgs.gov/fdsnws/event/1/query"
FEEDS = ["https://www.tsunami.gov/events/xml/PHEBAtom.xml", "https://www.tsunami.gov/events/xml/PAAQAtom.xml"]
CFG = dict(shallow_km=100, strong_shallow_km=70, l1_score=30, l1_shallow_mag=6.0,
           l2_mag=6.5, window_h=48, l2_window_h=24, hit_mag=5.0, hit_window_h=24, min_write_gap_min=55)
LABELS = {0: "Quiet", 1: "Standby", 2: "Active Watch", 3: "Official Bulletin"}
DISCLAIMER = ("Experimental readiness indicator for research and preparedness. Not a tsunami warning and not a "
              "prediction. Always follow official PTWC / NTWC / JMA / INCOIS bulletins.")
THREAT = re.compile(r"tsunami\s+(warning|watch|advisory)|tsunami\s+threat\s+message|hazardous tsunami", re.I)
NOTHREAT = re.compile(r"no\s+tsunami\s+threat|no\s+destructive|not\s+expected|information\s+statement|cancel", re.I)


def http_get(url, params=None, data=None, tries=4):
    if params:
        url += "?" + urllib.parse.urlencode(params)
    err = None
    for i in range(tries):
        try:
            req = urllib.request.Request(url, data=data, headers={"User-Agent": "thermyx-watch/1.0 (research)"})
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read()
        except Exception as e:
            err = e
            time.sleep(2 ** i)
    raise err


def iso(dt):
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_iso(s):
    return datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)


def fetch_quakes(start, end, minmag, bbox=None):
    p = dict(format="geojson", starttime=start.strftime("%Y-%m-%dT%H:%M:%S"), endtime=end.strftime("%Y-%m-%dT%H:%M:%S"),
             minmagnitude=minmag, orderby="time", limit=20000)
    if bbox:
        p.update(minlongitude=bbox[0], minlatitude=bbox[1], maxlongitude=bbox[2], maxlatitude=bbox[3])
    js = json.loads(http_get(FDSN, p))
    out = []
    for f in js["features"]:
        pr, (lon, lat, dep) = f["properties"], f["geometry"]["coordinates"][:3]
        if pr.get("type", "earthquake") != "earthquake" or pr.get("mag") is None:
            continue
        out.append(dict(id=f["id"], time=datetime.fromtimestamp(pr["time"] / 1000, tz=timezone.utc), mag=pr["mag"],
                        depth_km=dep, lat=lat, lon=lon, place=pr.get("place"), oceanic_flag=pr.get("tsunami") == 1))
    return out


def local(tag):
    return tag.split("}")[-1]


def fetch_bulletins(now):
    """Best-effort parse of the PTWC/NTWC Atom feeds. Returns (bulletins, feed_ok)."""
    out, ok = [], True
    for url in FEEDS:
        try:
            root = ET.fromstring(http_get(url, tries=3))
        except Exception:
            ok = False
            continue
        for e in root.iter():
            if local(e.tag) != "entry":
                continue
            d = {local(c.tag): (c.text or "").strip() for c in e}
            text = " ".join(filter(None, [d.get("title"), d.get("summary"), d.get("content")]))
            lat = lon = None
            if d.get("point"):
                try:
                    lat, lon = map(float, d["point"].split()[:2])
                except ValueError:
                    pass
            if lat is None:
                m = re.search(r"(\d+(?:\.\d+)?)\s*([NS])[\s,/]+(\d+(?:\.\d+)?)\s*([EW])", text)
                if m:
                    lat = float(m.group(1)) * (1 if m.group(2) == "N" else -1)
                    lon = float(m.group(3)) * (1 if m.group(4) == "E" else -1)
            try:
                upd = parse_iso(re.sub(r"\.\d+", "", d.get("updated", "")).replace("+00:00", "Z"))
            except Exception:
                continue
            if now - upd > timedelta(hours=CFG["l2_window_h"]):
                continue
            out.append(dict(feed=url.rsplit("/", 1)[-1], title=d.get("title"), updated=iso(upd), snippet=text[:300],
                            lat=lat, lon=lon, threat=bool(THREAT.search(text) and not NOTHREAT.search(text))))
    return out, ok


def in_bbox(lat, lon, b):
    return b[0] <= lon <= b[2] and b[1] <= lat <= b[3]


def assess(z, quakes, bulletins, now):
    evs, score, reasons, deep = [], 0.0, [], []
    for q in quakes:
        if not in_bbox(q["lat"], q["lon"], z["bbox"]):
            continue
        age = (now - q["time"]).total_seconds() / 3600
        shallow = q["depth_km"] <= CFG["shallow_km"]
        cand = shallow and q["oceanic_flag"] and q["mag"] >= CFG["l2_mag"] and age <= CFG["l2_window_h"]
        e = dict(id=q["id"], time=iso(q["time"]), mag=q["mag"], depth_km=round(q["depth_km"], 1), lat=q["lat"], lon=q["lon"],
                 place=q["place"], tsunamigenic=dict(shallow=shallow, strong_shallow=q["depth_km"] <= CFG["strong_shallow_km"],
                                                     oceanic_flag=q["oceanic_flag"], candidate=cand))
        evs.append((e, age))
        if shallow and age <= CFG["window_h"]:
            score += 8 * 10 ** (0.5 * (q["mag"] - 4.5)) * math.exp(-age / 24)
        elif not shallow and q["mag"] >= 5.5:
            deep.append(f"M{q['mag']} at {q['depth_km']:.0f} km ({q['id']})")
    score = min(99, round(score))
    zb = [b for b in bulletins if b["threat"] and b["lat"] is not None and in_bbox(b["lat"], b["lon"], z["bbox"])]
    tier = 0
    if score >= CFG["l1_score"]:
        tier = 1
        reasons.append(f"shallow-activity score {score} >= {CFG['l1_score']}")
    big = [e for e, a in evs if e["tsunamigenic"]["shallow"] and e["mag"] >= CFG["l1_shallow_mag"] and a <= CFG["l2_window_h"]]
    if big:
        tier = max(tier, 1)
        reasons.append("shallow M>=%.1f in last %dh" % (CFG["l1_shallow_mag"], CFG["l2_window_h"]))
    cands = [e for e, a in evs if e["tsunamigenic"]["candidate"]]
    if cands:
        tier = max(tier, 2)
        reasons.append("shallow offshore-flagged M>=%.1f: %s" % (CFG["l2_mag"], ", ".join(c["id"] for c in cands)))
    if zb:
        tier = 3
        reasons.append("official bulletin(s) from " + ", ".join(sorted({b["feed"] for b in zb})))
    if tier == 1 and any(e["mag"] >= CFG["l2_mag"] and e["tsunamigenic"]["shallow"] and not e["tsunamigenic"]["oceanic_flag"] for e, a in evs):
        reasons.append("shallow M6.5+ but USGS oceanic flag not set (possibly inland): held at Level 1")
    evs_sorted = sorted([e for e, a in evs if a <= CFG["window_h"]], key=lambda e: e["time"], reverse=True)
    return dict(id=z["id"], name=z["name"], target_city=z["target_city"], lat=z["lat"], lon=z["lon"], bbox=z["bbox"],
                tier=tier, tier_label=LABELS[tier], pressure_score=score, reasons=reasons,
                events_48h=len(evs_sorted), max_mag_48h=max((e["mag"] for e in evs_sorted), default=None),
                last_event_time=evs_sorted[0]["time"] if evs_sorted else None, events=evs_sorted,
                non_tsunamigenic_events_ignored=deep, bulletins=zb)


def load(p):
    try:
        return json.load(open(p))
    except Exception:
        return None


def dump(p, obj):
    OUT.mkdir(parents=True, exist_ok=True)
    Path(p).write_text(json.dumps(obj, allow_nan=False))


def wilson(k, n, z=1.96):
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0, c - h), 3), round(min(1, c + h), 3)]


def baseline(now):
    evs = fetch_quakes(now - timedelta(days=365), now, CFG["hit_mag"])
    t_end = now.timestamp()
    starts = np.arange(t_end - 365 * 86400, t_end - 86400, 3600)
    res = {}
    for z in ZONES:
        t = np.array(sorted(q["time"].timestamp() for q in evs if in_bbox(q["lat"], q["lon"], z["bbox"])))
        if len(t) == 0:
            res[z["id"]] = 0.0
            continue
        hit = (np.searchsorted(t, starts + 86400, "right") - np.searchsorted(t, starts, "right")) > 0
        res[z["id"]] = round(float(hit.mean()), 4)
    return dict(computed_at=iso(now), p_hit_24h_by_zone=res, definition="share of random 24h windows in the last 365 days with >=1 M>=%.1f quake in the zone" % CFG["hit_mag"])


def update_ledger(now, zones_out, prev_tiers, ledger):
    zb = {z["id"]: z for z in ZONES}
    flags = ledger["flags"]
    if prev_tiers is not None:
        for z in zones_out:
            if z["tier"] >= 1 and prev_tiers.get(z["id"], 0) == 0:
                recent = [f for f in flags if f["zone_id"] == z["id"] and now - parse_iso(f["flagged_at"]) < timedelta(hours=24)]
                if recent:
                    continue
                flags.append(dict(id=f"{z['id']}-{iso(now)}", zone_id=z["id"], flagged_at=iso(now), tier_at_flag=z["tier"],
                                  trigger_event_ids=[e["id"] for e in z["events"]], reasons=z["reasons"], status="open", hit=None,
                                  hit_events=[], resolve_at=iso(now + timedelta(hours=CFG["hit_window_h"]))))
    for f in flags:
        if f["status"] != "open" or now < parse_iso(f["resolve_at"]):
            continue
        try:
            evs = fetch_quakes(parse_iso(f["flagged_at"]), parse_iso(f["resolve_at"]), CFG["hit_mag"], zb[f["zone_id"]]["bbox"])
        except Exception:
            continue
        evs = [q for q in evs if q["id"] not in f["trigger_event_ids"]]
        f.update(status="resolved", hit=bool(evs), hit_events=[dict(id=q["id"], time=iso(q["time"]), mag=q["mag"]) for q in evs])
    b = ledger.get("baseline")
    if not b or now - parse_iso(b["computed_at"]) > timedelta(hours=24):
        try:
            ledger["baseline"] = b = baseline(now)
        except Exception as e:
            print("baseline failed:", e)
    done = [f for f in flags if f["status"] == "resolved"]
    hits = sum(1 for f in done if f["hit"])
    exp = sum(b["p_hit_24h_by_zone"].get(f["zone_id"], 0) for f in done) if b else None
    first = min((parse_iso(f["flagged_at"]) for f in flags), default=None)
    ledger["summary"] = dict(flags_total=len(flags), flags_resolved=len(done), hits=hits,
                             hit_rate=round(hits / len(done), 3) if done else None, hit_rate_95ci=wilson(hits, len(done)),
                             baseline_expected_hits=round(exp, 2) if exp is not None else None,
                             lift_vs_baseline=round(hits / exp, 2) if exp else None,
                             days_running=round((now - first).total_seconds() / 86400, 1) if first else 0,
                             claim_ready=bool(len(done) >= 30 and first and (now - first).days >= 30),
                             wording="Say 'flagged'. Do not publish accuracy until claim_ready is true.")
    return ledger


def send_alerts(changes):
    tok, chat, hook = os.environ.get("TELEGRAM_BOT_TOKEN"), os.environ.get("TELEGRAM_CHAT_ID"), os.environ.get("ALERT_WEBHOOK_URL")
    for c in changes:
        text = (f"THERMYX readiness: {c['name']} ({c['target_city']}) Level {c['from']} -> {c['to']} {LABELS[c['to']]}. "
                f"{'; '.join(c['reasons'])}. Experimental. Follow official bulletins.")
        for fn in (lambda: tok and chat and http_get(f"https://api.telegram.org/bot{tok}/sendMessage", data=urllib.parse.urlencode(dict(chat_id=chat, text=text)).encode(), tries=2),
                   lambda: hook and http_get(hook, data=json.dumps(dict(text=text, change=c)).encode(), tries=2)):
            try:
                fn()
            except Exception as e:
                print("alert failed:", e)


def main(now=None):
    now = now or datetime.now(timezone.utc).replace(microsecond=0)
    quakes = fetch_quakes(now - timedelta(hours=CFG["window_h"]), now, 4.5)
    bulletins, feed_ok = fetch_bulletins(now)
    zones_out = [assess(z, quakes, bulletins, now) for z in ZONES]
    prev = load(OUT / "watch.json")
    prev_tiers = {z["id"]: z["tier"] for z in prev["zones"]} if prev else None
    changes = []
    if prev_tiers is not None:
        for z in zones_out:
            if z["tier"] != prev_tiers.get(z["id"], 0):
                changes.append(dict(zone_id=z["id"], name=z["name"], target_city=z["target_city"], at=iso(now),
                                    **{"from": prev_tiers.get(z["id"], 0), "to": z["tier"]}, reasons=z["reasons"]))
    mapped = {id(b) for z in zones_out for b in z["bulletins"]}
    watch = dict(sample=False, generated_at=iso(now), source="USGS ComCat + NOAA PTWC/NTWC Atom feeds", disclaimer=DISCLAIMER,
                 tiers=LABELS, rules=CFG, official_feed_ok=feed_ok,
                 unmapped_bulletins=[b for b in bulletins if b["threat"] and id(b) not in mapped], zones=zones_out)
    sig = lambda w: json.dumps([[z["id"], z["tier"], [e["id"] for e in z["events"]]] for z in w["zones"]] + [w["official_feed_ok"], len(w["unmapped_bulletins"])])
    age_min = (now - parse_iso(prev["generated_at"])).total_seconds() / 60 if prev else 1e9
    if not prev or sig(prev) != sig(watch) or age_min >= CFG["min_write_gap_min"]:
        dump(OUT / "watch.json", watch)
    else:
        print("no material change")
    if changes:
        log = (load(OUT / "tier_changes.json") or dict(changes=[]))["changes"]
        dump(OUT / "tier_changes.json", dict(sample=False, changes=(changes + log)[:300]))
        send_alerts(changes)
    led = load(OUT / "flag_ledger.json") or dict(sample=False, definition=(
        "A zone is flagged when it moves from Quiet to Standby or higher. Hit = at least one M>=%.1f quake in the zone bbox "
        "in the %dh after the flag, excluding the trigger events. Baseline = chance of a hit in a random %dh window." % (CFG["hit_mag"], CFG["hit_window_h"], CFG["hit_window_h"])),
        flags=[], baseline=None, summary=None)
    dump(OUT / "flag_ledger.json", update_ledger(now, zones_out, prev_tiers, led))
    print("tiers:", {z["id"]: z["tier"] for z in zones_out if z["tier"]}, "changes:", len(changes), "feed_ok:", feed_ok)


if __name__ == "__main__":
    main()
