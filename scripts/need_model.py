import json, sys
from datetime import datetime, timedelta, timezone
try:
    a = json.load(open("final/model_validation.json"))["regions"][0]["current_forecast"]["as_of"]
    age = datetime.now(timezone.utc) - datetime.strptime(a, "%Y-%m-%dT%H:%MZ").replace(tzinfo=timezone.utc)
    old = age > timedelta(hours=6)
except Exception:
    old = True
sys.exit(0 if old else 1)
