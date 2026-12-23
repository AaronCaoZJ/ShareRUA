"""Optional public HF counters. Never use the private preview access token here."""
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from http.client import HTTPException
import json
from pathlib import Path
import re
from urllib.request import urlopen


def fetch_stats(repo):
    if not re.fullmatch(r"[a-zA-Z0-9_.-]+/[a-zA-Z0-9_.-]+", repo) or any(x in (".", "..") for x in repo.split("/")):
        return {}
    url = f"https://huggingface.co/api/datasets/{repo}?expand=downloads&expand=downloadsAllTime&expand=likes"
    try:
        with urlopen(url, timeout=10) as response:
            data = json.load(response)
    except (OSError, ValueError, HTTPException):
        return {}
    if not isinstance(data, dict) or data.get("id") != repo:
        return {}
    return {k: data[k] for k in ("downloads", "downloadsAllTime", "likes")
            if type(data.get(k)) is int and data[k] >= 0}


def collect_impact(datasets, history_path: Path, today: date = None):
    today = today or datetime.now(timezone.utc).date()
    dates = [(today - timedelta(days=i)).isoformat() for i in range(14, -1, -1)]
    try:
        history = json.loads(history_path.read_text(encoding="utf8"))
    except (OSError, ValueError):
        history = {}
    repos = sorted({d["hf_dataset_id"] for d in datasets if d.get("hf_dataset_id")
                    and not d.get("is_example") and not d.get("is_superseded")
                    and d.get("validation_status") == "PASS"})
    snapshots, stats = {}, {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for repo, current in zip(repos, pool.map(fetch_stats, repos)):
            old = history.get(repo) if isinstance(history, dict) else None
            series = {day: old[day] for day in dates if isinstance(old, dict)
                      and type(old.get(day)) is int and old[day] >= 0}
            if "downloadsAllTime" in current:
                series[dates[-1]] = current["downloadsAllTime"]
            snapshots[repo] = series
            if not current:
                continue
            # Never extrapolate missing days or treat a counter reset as negative growth.
            def delta(start, end):
                a, b = series.get(dates[start]), series.get(dates[end])
                if a is not None and b is not None and b >= a:
                    return b - a
                return None

            if "downloadsAllTime" in current:
                current["week"] = delta(7, 14)
                current["previous"] = delta(0, 7)
                current["daily"] = [delta(i, i+1) for i in range(7, 14)]
            stats[repo] = current
    history_path.parent.mkdir(parents=True, exist_ok=True)
    history_path.write_text(json.dumps(snapshots, sort_keys=True), encoding="utf8")
    print(f"Public HF metrics: {len(stats)}/{len(repos)} repos")
    return {"date": dates[-1], "repos": stats}
