"""Main daily model, split slopes and zero-referenced restricted cubic spline."""
import numpy as np

from .matched import Panel, count, effect, fit, number

KNOTS = (-5.6, 0., 5.3)


def nonlinear(x, knots, reference):
    a, b, c = knots
    if not a < b < c:
        raise ValueError("Spline knots must increase")
    span = c - a
    def term(z):
        z = np.asarray(z, dtype=float)
        capped = np.minimum(c, z)
        first = np.maximum(0., capped - a) / span
        middle = np.maximum(0., capped - b) / span
        return span * (first ** 3 - middle ** 3 * span / (c - b)) + 3 * (b - a) / span * np.maximum(0., z - c)
    return term(x) - term(reference)


def analyze(rows, quartiles=None, histogram_edges=None):
    panel = Panel(rows)
    fall = panel.column("fall_hpa")
    linear = fit(panel, [fall], policy="daily")
    linear["per_10_hpa"] = effect(linear, [10])
    if quartiles is not None:
        if len(quartiles) != 2:
            raise ValueError("Supply both approved quartiles")
        q1, q3 = map(number, quartiles)
        if not np.isfinite([q1, q3]).all() or not q1 < q3:
            raise ValueError("Expected two increasing finite quartiles")
        linear["iqr"] = dict(q1=q1, q3=q3, effect=effect(linear, [q3 - q1]))
    split = fit(panel, [np.maximum(fall, 0), np.maximum(-fall, 0)], policy="daily")
    split["fall_per_hpa"], split["rise_per_hpa"] = effect(split, [1, 0]), effect(split, [0, 1])
    spline = fit(panel, [fall, nonlinear(fall, KNOTS, 0)], policy="spline")
    complete = fall[np.isfinite(fall)]
    grid = np.union1d(complete, KNOTS)
    points = []
    if spline["beta"] is not None:
        for x, basis in zip(grid, nonlinear(grid, KNOTS, 0)):
            if x == 0:
                e = dict(status="reference", ratio=1., ci=[1., 1.])
            else:
                e = effect(spline, [x, basis])
            points.append(dict(fall_hpa=float(x), ratio=e["ratio"], ci=e["ci"]))
        if any(p["ci"] is None for p in points) or effect(spline, [0, 1])["p"] is None:
            spline["status"] = "estimate_only"
    spline.update(knots=list(KNOTS), reference=0., curve=points, nonlinear_test=effect(spline, [0, 1]))
    result = dict(linear=linear, split=split, spline=spline)
    if histogram_edges is not None:
        edges = np.array([number(x) for x in histogram_edges])
        if len(edges) < 2 or not np.isfinite(edges).all() or not np.all(np.diff(edges) > 0):
            raise ValueError("Histogram edges must be finite and increasing")
        values, _ = np.histogram(complete, edges)
        if values.sum() != len(complete):
            raise ValueError("Histogram edges must cover the complete daily sample")
        result["histogram"] = dict(edges=edges.tolist(), counts=values.tolist(), denominator=len(complete))
    return result


def profile_models(profiles):
    """Fixed fits on upstream-qualified profile panels; site inclusion and weather linkage are supplied."""
    names = {"primary", "quality", "location_history", "distance", "station_tie"}
    if not {"primary", "quality", "location_history"} <= profiles.keys() <= names:
        raise ValueError("Expected the three required exposure profiles and optional spatial sensitivities")
    output = {}
    for name in sorted(names):
        if name not in profiles:
            output[name + "_main"] = {"status":"not_run", "reason":"profile_not_supplied"}
            continue
        rows = profiles[name]
        Panel(rows)
        if any(type(r["main_period"]) is not bool for r in rows):
            raise ValueError("main_period must be boolean")
        if name == "primary" and any(type(r["stable_support"]) is not bool for r in rows):
            raise ValueError("stable_support must be boolean")
        main = [r for r in rows if r["main_period"]]
        def simple(selected, outcome):
            p = Panel([dict(r, count=count(r[outcome])) for r in selected])
            model = fit(p, [p.column("fall_hpa")], policy="daily")
            model["per_10_hpa"] = effect(model, [10])
            return model
        if name == "primary":
            base = analyze(main)
            output["primary_main"], output["primary_split"], output["primary_spline"] = base["linear"], base["split"], base["spline"]
            output["primary_linked"] = simple(main, "linked_count")
            output["primary_stable"] = simple([r for r in main if r["stable_support"]], "stable_count")
            output["primary_extended"] = simple(rows, "count")
        else:
            output[name + "_main"] = simple(main, "count")
    return output
