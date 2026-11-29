"""Hourly refresh: add new quakes to the catalogs and write the 7-day recent-quakes feed."""
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

import quakes_pull as qp

FEED_MINMAG = {"socal": 2.0, "japan": 2.5, "ne_india": 2.5}
NAMES = {"socal": ("Southern California", [-118.0, 34.5]),
         "japan": ("Central / NE Japan", [139.5, 37.5]),
         "ne_india": ("NE India / Indo-Burma", [92.0, 25.25])}
OUT = Path("data/exports/quakes")


def update_catalog(zone, now):
    f = qp.OUT / f"{zone}.csv.gz"
    if not f.exists():
        qp.pull_zone(zone)
        return pd.read_csv(f)
    old = pd.read_csv(f)
    last = pd.to_datetime(old["time"], utc=True).max().tz_convert(None)
    new = qp.fetch(zone, (last - timedelta(days=3)).to_pydatetime(), now)
    new = new[[c for c in qp.COLS if c in new.columns]]
    cat = pd.concat([old, new], ignore_index=True).drop_duplicates("id", keep="last").sort_values("time")
    cat.to_csv(f, index=False)
    (qp.OUT / f"{zone}.meta.json").write_text(json.dumps({"pulled_through": now.strftime("%Y-%m-%d"), "n": len(cat)}))
    print(f"{zone}: {len(new):,} fetched, catalog now {len(cat):,}")
    return cat


def clean(v):
    return None if pd.isna(v) else v


def recent_block(zone, cat, now):
    mm = FEED_MINMAG[zone]
    df = qp.fetch(zone, now - timedelta(days=7), now, minmag=mm)
    quakes = [dict(time=clean(r.get("time")), lat=clean(r.get("latitude")), lon=clean(r.get("longitude")),
                   depth_km=clean(r.get("depth")), mag=clean(r.get("mag")), place=clean(r.get("place")))
              for r in df.to_dict("records")]
    quakes.sort(key=lambda q: q["time"] or "", reverse=True)
    t = pd.to_datetime(cat["time"], utc=True)
    year = cat[(t > pd.Timestamp(now, tz="UTC") - pd.Timedelta(days=365)) & (cat["mag"] >= mm)]
    weekly = len(year) / 52.14
    name, center = NAMES[zone]
    return dict(region_id=zone, name=name, center=center, min_magnitude=mm, count_7d=len(quakes),
                typical_weekly_count=round(weekly, 1),
                activity_vs_typical=round(len(quakes) / weekly, 2) if weekly else None,
                largest_magnitude_7d=max((q["mag"] for q in quakes if q["mag"] is not None), default=None),
                quakes=quakes)


if __name__ == "__main__":
    now = datetime.now(timezone.utc).replace(tzinfo=None, microsecond=0)
    zones = []
    for z in qp.ZONES:
        cat = update_catalog(z, now)
        zones.append(recent_block(z, cat, now))
    OUT.mkdir(parents=True, exist_ok=True)
    feed = dict(sample=False, generated_at=now.strftime("%Y-%m-%dT%H:%M:%SZ"), source="USGS ComCat (earthquake.usgs.gov)",
                window_days=7, zones=zones)
    (OUT / "recent_quakes.json").write_text(json.dumps(feed, allow_nan=False))
    print("wrote", OUT / "recent_quakes.json")
