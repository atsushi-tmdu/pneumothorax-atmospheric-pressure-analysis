"""Arithmetic for artificial examples of daily and hourly pressure exposures."""
from datetime import date, datetime, time, timedelta, timezone
import json
from pathlib import Path

JST = timezone(timedelta(hours=9))
CONFIG = json.loads(Path(__file__).with_name("config.json").read_text(encoding="utf8"))
WIDTHS = tuple(CONFIG["hour_widths"])

def daily_fall(previous_two_days, previous_day):
    """Signed fall in tenths of hPa. Missing observations propagate."""
    if previous_two_days is None or previous_day is None:
        return None
    if any(type(value) is not int for value in (previous_two_days, previous_day)):
        raise ValueError("Expected integer tenths of hPa")
    return previous_two_days - previous_day

def jst_reading(day, hour):
    """Turn a local hour label, including 24:00, into an aware time."""
    if type(day) is not date or type(hour) is not int or not 0 <= hour <= 24:
        raise ValueError("Invalid date or hourly label")
    return datetime.combine(day, time.min, JST) + timedelta(hours=hour)

def complete_window(observations, study_day, width):
    """Read every hour up to 23:00 JST on the previous day. None marks an incomplete window."""
    if width not in WIDTHS:
        raise ValueError("Unsupported window")
    end = jst_reading(study_day, 0) - timedelta(hours=1)
    values = [observations.get(end - timedelta(hours=i)) for i in reversed(range(width))]
    if any(v is None for v in values):
        return None
    return metrics(values)

def metrics(tenths):
    if len(tenths) < 2 or any(type(v) is not int for v in tenths):
        raise ValueError("At least two integer readings are required")
    peak = tenths[0]
    fall = 0
    for value in tenths[1:]:
        fall = max(fall, peak - value)
        peak = max(peak, value)
    first = tenths[0] - min(tenths)
    fixed = {}
    for lag in CONFIG["fixed_intervals_hours"]:
        if lag < len(tenths):
            fixed[str(lag)] = max(0, max(a-b for a, b in zip(tenths, tenths[lag:])))
    return {"max_fall":fall, "range":max(tenths)-min(tenths), "first_fall":first,
            "first_at_least_18":first >= CONFIG["threshold_tenths_hpa"],
            "any_at_least_18":fall >= CONFIG["threshold_tenths_hpa"], "fixed_fall":fixed}

def informative_stratum(counts, exposures):
    if len(counts) != len(exposures) or any(type(n) is not int or n < 0 for n in counts):
        raise ValueError("Unaligned observations or invalid admission count")
    observed = [(n,x) for n,x in zip(counts,exposures) if x is not None]
    return sum(n for n,x in observed) > 0 and len({x for n,x in observed}) > 1

if __name__ == "__main__":
    case = json.loads((Path(__file__).parent/"examples"/"artificial.json").read_text(encoding="utf8"))
    print(json.dumps(metrics(case["pressure_tenths"]),sort_keys=True))
