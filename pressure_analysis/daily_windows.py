"""Exploratory daily contrasts from prequalified, key-aligned exposure windows."""
import numpy as np

from .daily import KNOTS, nonlinear
from .matched import Panel, effect, fit

WIDTHS = (24, 72, 96)


def calibration(panel):
    start, end, fall = (panel.column(k) for k in ("start_hpa", "end_hpa", "fall24"))
    use = np.isfinite(fall)
    if not use.any() or not (np.isfinite(start[use]).all() and np.isfinite(end[use]).all()):
        raise ValueError("Incomplete calibration inputs")
    q = np.quantile(start[use], [0.1, 0.25, 0.5, 0.75, 0.9], method="linear")
    return dict(start_percentiles=q.tolist(), midpoint_median=float(np.median((start[use] + end[use]) / 2)),
                complete_days=int(use.sum()))


def holm_four(values):
    if len(values) != 4:
        raise ValueError("Expected the four prespecified exploratory tests")
    answer = dict.fromkeys(values)
    adjusted = 0.
    for rank, (name, p) in enumerate(sorted(((k, p) for k, p in values.items() if p is not None), key=lambda x:x[1])):
        if not 0 <= p <= 1:
            raise ValueError("Invalid p-value")
        adjusted = max(adjusted, min(1., (4 - rank) * p))
        answer[name] = adjusted
    return answer


def support_summary(panel, start, fall, mask):
    def limits(x):
        values=x[mask]
        return [float(values.min()),float(values.max())] if values.size else None
    return dict(**panel.totals(mask), start_range=limits(start), fall_range=limits(fall))


def joint_support(panel, start, fall, target):
    use = np.isfinite(fall) & (np.abs(start - target) <= 2.5)
    levels = np.unique(start[use])
    lower, upper = levels[levels <= target], levels[levels >= target]
    bounds = None
    if len(lower) and len(upper):
        brackets = [lower[-1], upper[0]]
        bounds = [float(np.interp(target, brackets, [op(fall[use & (start == v)]) for v in brackets]))
                  for op in (np.min, np.max)]
    around = [support_summary(panel,start,fall,use & (np.abs(fall - f) <= 1)) for f in (0, 10)]
    return dict(supported=bool(bounds and bounds[0] <= 0 and bounds[1] >= 10 and all(a["days"] for a in around)),
                envelope=bounds, near_start=support_summary(panel,start,fall,use), near_endpoints=around)


def analyze(payload):
    panel = Panel(payload["rows"])
    settings = calibration(panel)
    if settings != payload["calibration"]:
        raise ValueError("Frozen exposure calibration differs")
    start, end = panel.column("start_hpa"), panel.column("end_hpa")
    falls = {w: panel.column("fall" + str(w)) for w in WIDTHS}
    masks = {w: np.isfinite(x) for w, x in falls.items()}
    if (np.any(masks[96] & ~masks[72]) or np.any(masks[72] & ~masks[24]) or
            not np.array_equal(np.isfinite(start), masks[24]) or np.any(masks[24] & ~np.isfinite(end))):
        raise ValueError("Inconsistent daily windows")
    p10, p25, median, p75, p90 = settings["start_percentiles"]
    s = (start - median) / 10
    f = falls[24] / 10
    mid = ((start + end) / 2 - settings["midpoint_median"]) / 10
    out = {}

    def model(name, columns, weights, mask=None, binary=False):
        item = fit(panel, columns, eligible=mask, binary=binary)
        item["effects"] = {label: effect(item, v) for label, v in weights.items()}
        out[name] = item
        return item

    a = model("start_adjusted", [s, f], dict(start=[1,0], fall=[0,1]))
    knots = (p10, median, p90)
    if p10 < median < p90:
        curve = model("start_curve", [s, nonlinear(start, knots, median)/10, f], {"nonlinearity":[0,1,0]})
        for label, x in (("p10",p10), ("p25",p25), ("p75",p75), ("p90",p90)):
            v = [(x - median)/10, float(nonlinear(x, knots, median))/10, 0]
            curve["effects"][label] = (dict(status="reference", ratio=1., ci=[1.,1.]) if x == median and curve["beta"] is not None
                                       else effect(curve, v))
    else:
        out["start_curve"] = dict(status="not_estimable", reason="tied_knots", beta=None)
    model("previous_day", [(end - median)/10], {"previous":[1]})
    interaction = model("start_interaction", [s,f,s*f], {"interaction":[0,0,1]})
    if interaction["beta"] is not None:
        bs,bf,bi=interaction["beta"]
        shift=(settings["midpoint_median"]-median)/10
        interaction["equivalent_midpoint_coefficients"]=dict(absorbed_constant=bs*shift,midpoint=bs,
                fall=bf+bs/2+bi*shift,midpoint_times_fall=bi,fall_squared=bi/2)
    model("midpoint_interaction", [mid,f,mid*f], {"interaction":[0,0,1]})
    curved = model("curved_fall_interaction", [s,f,s*f,nonlinear(falls[24],KNOTS,0)/10], {"interaction":[0,0,1,0]})
    support = {}
    for label, x in (("p25",p25), ("p50",median), ("p75",p75)):
        sup = joint_support(panel, start, falls[24], x)
        support[label] = sup
        v = [0, 1, (x-median)/10]
        interaction["effects"]["slope_"+label] = effect(interaction, v)
        for item, weights in ((interaction,v),(curved,[*v,float(nonlinear(10.,KNOTS,0))/10])):
            item["effects"]["supported_"+label] = (effect(item, weights) if sup["supported"]
                                                   else dict(status="outside_joint_support",ratio=None,ci=None))
    for w in WIDTHS:
        model("fall"+str(w), [falls[w]/10], {"fall":[1]})
        if w != 96:
            model("common96_fall"+str(w), [falls[w]/10], {"fall":[1]}, masks[96])
    for k, w, cutoff in (("drop96",96,18), ("rise72",72,15), ("range96",96,22)):
        x = panel.column(k)
        if not np.array_equal(np.isfinite(x),masks[w]):
            raise ValueError("Threshold and signed window completeness differ")
        exposed = x > cutoff if k == "range96" else x >= cutoff
        model(k, [exposed.astype(float)], {"threshold":[1]}, masks[w], binary=True)
    family = dict(start=a["effects"]["start"]["p"], interaction=interaction["effects"]["interaction"]["p"],
                  fall72=out["fall72"]["effects"]["fall"]["p"], fall96=out["fall96"]["effects"]["fall"]["p"])
    windows = {str(w): dict(complete=panel.totals(masks[w]), incomplete=panel.totals(~masks[w]),
                            lost_from_24=panel.totals(masks[24] & ~masks[w])) for w in WIDTHS}
    extremes={}
    for label,level in (("low_start",start<=p10),("high_start",start>=p90)):
        for side,band in (("fall_ge10",falls[24]>=10),("fall_lt10",falls[24]<10)):
            extremes[label+"_"+side]=support_summary(panel,start,falls[24],masks[24] & level & band)
    coupling={}
    for name,series in (("start",start),("end",end),("midpoint",(start+end)/2)):
        x,delta=series[masks[24]],falls[24][masks[24]]
        coupling[name]=float(np.corrcoef(x,delta)[0,1]) if np.ptp(x)>0 and np.ptp(delta)>0 else None
    return dict(calibration=settings, models=out, support=support, windows=windows, raw_p=family,
                holm_p=holm_four(family), extreme_support=extremes, coupling=coupling)
