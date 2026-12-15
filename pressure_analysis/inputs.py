"""Validate one of the four shipped local input contracts before analysis."""
from datetime import date
import json
from math import isfinite
from pathlib import Path

DEFINITIONS = json.loads((Path(__file__).resolve().parents[1]/"schemas/analysis-input.schema.json")
                         .read_text(encoding="utf-8"))["$defs"]


def validate_96_windows(rows):
    """A 96-reading window supplies all its measurements together for one pressure series."""
    fields = set(DEFINITIONS["long"]["anyOf"][1]["required"])
    for row in rows:
        for series in ("station", "sea_level"):
            windows = row["series"].get(series)
            if not isinstance(windows, dict) or "96" not in windows:
                raise ValueError("Each pressure series requires an explicit 96-hour window or null")
            window = windows["96"]
            if window is None:
                continue
            if not isinstance(window, dict) or window.keys() != fields:
                raise ValueError("A 96-hour window must be complete or null")
            if any(type(v) not in (float, int) or not isfinite(v) for v in window.values()):
                raise ValueError("A 96-hour window must contain only finite measurements or be null")
            if not 0 <= window["first_fall"] <= window["fall"] <= window["range"]:
                raise ValueError("96-hour falls must satisfy 0 <= first_fall <= fall <= range")
            if window["first_fall"] < max(0, -window["end_minus_start"]):
                raise ValueError("96-hour first_fall is smaller than the first-to-last decline")
            for field in ("fall_3h", "fall_6h", "fall_12h", "fall_24h"):
                if not 0 <= window[field] <= window["fall"]:
                    raise ValueError(f"96-hour {field} must be nonnegative and at most the any-start fall")


def validate(name, payload):
    def visit(rule, value, location):
        if "$ref" in rule:
            visit(DEFINITIONS[rule["$ref"].split("/")[-1]], value, location)
            return
        if "anyOf" in rule:
            # The window variants in these contracts are exactly null or an object.
            if value is not None:
                visit(rule["anyOf"][1], value, location)
            return
        if "enum" in rule:
            if value not in rule["enum"]:
                raise ValueError(f"Unknown category at {location}")
            return
        kind = rule["type"]
        if isinstance(kind, list):
            if value is None:
                return
            kind = next(k for k in kind if k != "null")
        if kind == "object":
            if not isinstance(value, dict) or not set(rule["required"]) <= value.keys() <= rule["properties"].keys():
                raise ValueError(f"Unexpected or missing fields at {location}")
            for k, child in value.items():
                visit(rule["properties"][k], child, f"{location}.{k}")
        elif kind == "array":
            if not isinstance(value, list) or not rule.get("minItems",0) <= len(value) <= rule.get("maxItems",len(value)):
                raise ValueError(f"Unexpected array at {location}")
            for i,child in enumerate(value):
                visit(rule["items"], child, f"{location}[{i}]")
        elif kind == "integer":
            if type(value) is not int or value < rule["minimum"]:
                raise ValueError(f"Invalid count at {location}")
        elif kind == "number":
            if type(value) not in (int,float) or not isfinite(value):
                raise ValueError(f"Invalid measurement at {location}")
        elif kind == "boolean":
            if type(value) is not bool:
                raise ValueError(f"Expected a boolean at {location}")
        elif kind == "string":
            if not isinstance(value,str) or len(value)<rule.get("minLength",0):
                raise ValueError(f"Invalid text at {location}")
            if rule.get("format")=="date" and date.fromisoformat(value).isoformat()!=value:
                raise ValueError(f"Expected YYYY-MM-DD at {location}")
        else:
            raise ValueError("Unrecognized shipped schema keyword")
    visit(DEFINITIONS[name.replace("-","_")],payload,"input")
    if name == "hourly":
        rows = payload["rows"]
        if len({(row["site"], row["day"]) for row in rows}) != len(rows):
            raise ValueError("Repeated site and date")
        validate_96_windows(rows)
