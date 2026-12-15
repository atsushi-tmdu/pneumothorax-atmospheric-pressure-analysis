"""Hourly pressure models from qualified window summaries in hPa."""
from math import erfc, exp, pi, sqrt
import numpy as np

from pressure import metrics
from .inputs import validate_96_windows
from .matched import Panel, effect, fit, number

WIDTHS = (24, 48, 72, 96, 120)
LAGS = (3, 6, 12, 24)
THRESHOLDS = (("fall_24_ge10",24,"fall",10,False), ("fall_96_ge18",96,"fall",18,False),
              ("rise_72_ge15",72,"rise",15,False), ("range_96_gt22",96,"range",22,True),
              ("first_fall_24_ge10",24,"first_fall",10,False), ("first_fall_96_ge18",96,"first_fall",18,False),
              ("first_rise_72_ge15",72,"first_rise",15,False), ("range_96_ge22",96,"range",22,False))


def window_record(readings):
    """One already quality- and continuity-qualified consecutive window in integer tenths of hPa."""
    if len(readings) not in WIDTHS:
        raise ValueError("Unsupported number of consecutive readings")
    if any(x is None for x in readings):
        return None
    decreases = metrics(readings)
    increases = metrics([-x for x in readings])
    units = dict(fall=decreases["max_fall"], rise=increases["max_fall"], range=decreases["range"],
                 end_minus_start=readings[-1]-readings[0], first_fall=decreases["first_fall"], first_rise=increases["first_fall"])
    units.update({"fall_"+k+"h":v for k,v in decreases["fixed_fall"].items()})
    return {k:v/10 for k,v in units.items()}


def joint(model):
    v = model.get("covariance")
    if not model["valid_covariance"] or v is None or np.linalg.matrix_rank(v) != 3 or np.min(np.linalg.eigvalsh(v)) <= 0:
        return dict(status="not_estimable", p=None)
    b = model["beta"]
    chi = max(0., float(np.dot(b,np.linalg.solve(v,b))))
    return dict(status="estimated", df=3, statistic=chi, p=erfc(sqrt(chi/2))+sqrt(2*chi/pi)*exp(-chi/2))


def analyze(rows):
    panel = Panel(rows)
    validate_96_windows(rows)
    depth = [r["prior_days"] for r in rows]
    if any(type(d) is not int or d < 0 for d in depth):
        raise ValueError("prior_days must be a nonnegative integer")
    if any(r["station_group"] is not None and not isinstance(r["station_group"],str) for r in rows):
        raise ValueError("Invalid station group")
    stations = [("missing", "") if r["station_group"] is None else ("known", r["station_group"]) for r in rows]
    station_code = np.unique(stations,axis=0,return_inverse=True)[1] if stations else np.array([], int)
    results = {}
    for series in ("station","sea_level"):
        store = [r["series"][series] for r in rows]

        def feature(key, column, needed):
            values = []
            for record, days in zip(store,depth):
                win = record[str(key)]
                if win is None or days < needed:
                    values.append(np.nan)
                else:
                    v = number(win[column])
                    if not np.isfinite(v):
                        raise ValueError("Use null for the entire incomplete pressure window")
                    values.append(v)
            return np.array(values, dtype=float)

        def single(x, *, binary=False, temperature=None, alternate=False):
            variables = [x] if temperature is None else [x,temperature]
            fit_result = fit(panel, variables, binary=binary, stations=station_code if alternate else None)
            fit_result["effect"] = effect(fit_result, [1]+[0]*(len(variables)-1))
            complete = np.isfinite(np.column_stack(variables)).all(axis=1)
            fit_result["exposed"] = panel.totals(complete & (x > 0))
            fit_result["unexposed"] = panel.totals(complete & (x <= 0))
            return fit_result

        models = {}
        for w in WIDTHS:
            for field in ("fall","rise","range","end_minus_start", *("fall_"+str(l)+"h" for l in LAGS)):
                label = str(w)+"_"+field
                if w == 24 and field == "fall_24h":
                    models[label] = dict(status="structurally_unavailable", reason="24 readings span 23 hours")
                    continue
                x = feature(w,field,w//24) / 10
                principal = series == "station" and w == 96 and field in ("fall","range")
                models[label] = single(x,alternate=principal)
                if principal:
                    temp = panel.column("temperature96_c") / 5
                    matched = np.where(np.isfinite(temp), x, np.nan)
                    models[label+"_temperature_subset"] = single(matched)
                    models[label+"_temperature_adjusted"] = single(x,temperature=temp)
        fall96_masks = {}
        for label,w,field,cut,strict in THRESHOLDS:
            x = feature(w,field,w//24)
            complete = np.isfinite(x)
            flag = x > cut if strict else x >= cut
            if w == 96 and field in ("first_fall", "fall"):
                fall96_masks[field] = (complete, complete & flag)
            models[label] = single(np.where(complete,flag,np.nan),binary=True)
        full = np.isfinite(feature(120,"fall",5))
        blocks = [feature(k,"fall",5)/10 for k in ("24","middle_48","earliest_48")]
        block = fit(panel,blocks,eligible=full)
        common_blocks=full & np.isfinite(np.column_stack(blocks)).all(axis=1)
        block["exposed_by_block"]=[panel.totals(common_blocks & (col>0)) for col in blocks]
        block["block_effects"] = [effect(block, direction) for direction in np.eye(3)]
        block["all_three"] = effect(block,[1,1,1])
        block["joint_test"] = joint(block)
        models["lag_blocks"] = block
        first, any_start = models["first_fall_96_ge18"], models["fall_96_ge18"]
        complete, first_days = fall96_masks["first_fall"]
        any_complete, any_days = fall96_masks["fall"]
        if not np.array_equal(complete, any_complete) or (first_days & ~any_days).any():
            raise ValueError("96-hour thresholds require the same complete site-days and first-start within any-start")
        results[series] = dict(models=models, threshold96=dict(complete_days=int(np.count_nonzero(complete)),
                first_days=int(np.count_nonzero(first_days)), any_days=int(np.count_nonzero(any_days)),
                additional_days=int(np.count_nonzero(any_days & ~first_days)),
                first_informative_admissions=first["informative_admissions"],
                any_informative_admissions=any_start["informative_admissions"]))
    return results
