"""Download USGS earthquake catalogs for the 3 pilot zones.

    python scripts/quakes_pull.py            # all zones
    python scripts/quakes_pull.py socal      # one zone

Saves data/quakes/<zone>.csv.gz (+ <zone>.meta.json). Safe to re-run: finished
past years are cached in data/quakes/raw/, only the current year is re-downloaded.
"""
import io
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

API = "https://earthquake.usgs.gov/fdsnws/event/1/query"
LIMIT = 20000  # USGS hard cap per request; busy periods are split in halves
ZONES = {
    # bbox = (west, south, east, north). minmag differs because small quakes are
    # only completely recorded in some places (see notes in quakes_model.py).
    "socal":    dict(bbox=(-121.0, 32.5, -115.0, 36.5), minmag=1.0),
    "japan":    dict(bbox=(136.0, 35.0, 143.0, 40.0), minmag=2.5),
    "ne_india": dict(bbox=(88.0, 22.0, 96.0, 28.5), minmag=2.5),
}
COLS = ["time", "latitude", "longitude", "depth", "mag", "magType", "id"]
OUT = Path("data/quakes")


def fetch(zone, start, end, minmag=None):
    """All earthquakes in [start, end) as a DataFrame (splits the range if too big)."""
    z = ZONES[zone]
    w, s, e, n = z["bbox"]
    q = dict(format="csv", eventtype="earthquake", orderby="time-asc", limit=LIMIT,
             starttime=start.strftime("%Y-%m-%dT%H:%M:%S"), endtime=end.strftime("%Y-%m-%dT%H:%M:%S"),
             minmagnitude=z["minmag"] if minmag is None else minmag, minlongitude=w, minlatitude=s, maxlongitude=e, maxlatitude=n)
    url = API + "?" + urllib.parse.urlencode(q)
    text = ""
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "quakes-pull/0.1"})
            with urllib.request.urlopen(req, timeout=180) as r:
                text = r.read().decode("utf-8")
            break
        except (urllib.error.URLError, TimeoutError) as err:
            print(f"   retry {attempt + 1} ({err})")
            time.sleep(5 * (attempt + 1))
    else:
        raise RuntimeError(f"USGS request kept failing: {url}")
    time.sleep(0.4)  # be polite
    df = pd.read_csv(io.StringIO(text)) if text.strip() else pd.DataFrame(columns=COLS)
    if len(df) >= LIMIT and (end - start) > timedelta(hours=1):
        mid = start + (end - start) / 2
        return pd.concat([fetch(zone, start, mid, minmag), fetch(zone, mid, end, minmag)], ignore_index=True)
    return df


def pull_zone(zone, first_year=2000):
    now = datetime.now(timezone.utc).replace(tzinfo=None, microsecond=0)
    (OUT / "raw").mkdir(parents=True, exist_ok=True)
    parts = []
    for year in range(first_year, now.year + 1):
        f = OUT / "raw" / f"{zone}_{year}.csv"
        if f.exists() and year < now.year:
            parts.append(pd.read_csv(f))
            continue
        end = min(datetime(year + 1, 1, 1), now)
        df = fetch(zone, datetime(year, 1, 1), end)
        df.to_csv(f, index=False)
        print(f"{zone} {year}: {len(df):,} quakes")
        parts.append(df)
    allq = pd.concat(parts, ignore_index=True)
    allq = allq[[c for c in COLS if c in allq.columns]].dropna(subset=["time", "mag"])
    allq = allq.drop_duplicates("id").sort_values("time")
    allq.to_csv(OUT / f"{zone}.csv.gz", index=False)
    (OUT / f"{zone}.meta.json").write_text(json.dumps({"pulled_through": now.strftime("%Y-%m-%d"), "n": len(allq)}))
    print(f"== {zone}: {len(allq):,} quakes saved to {OUT / (zone + '.csv.gz')}")


if __name__ == "__main__":
    for z in (sys.argv[1:] or ZONES):
        pull_zone(z)
