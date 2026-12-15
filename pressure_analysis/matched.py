"""Conditional count likelihood for already eligible, unique site-days."""
from datetime import date
from math import erfc, exp, expm1, isfinite, sqrt

import numpy as np
from linear_model import unresolved_one_term_fit

Z95 = 1.959963984540054


def number(value):
    if value is None:
        return np.nan
    if type(value) not in (float, int) or not isfinite(value):
        raise ValueError("A measurement must be finite or JSON null")
    return float(value)


def count(value):
    if type(value) is not int or value < 0:
        raise ValueError("Expected a nonnegative integer admission count")
    return value


class Panel:
    def __init__(self, rows):
        if not isinstance(rows, list):
            raise ValueError("Expected an array of site-days")
        keys = []
        for r in rows:
            site, day = r["site"], r["day"]
            if not isinstance(site, str) or not site or date.fromisoformat(day).isoformat() != day:
                raise ValueError("Expected a nonempty site and YYYY-MM-DD")
            keys.append((site, day))
        if len(set(keys)) != len(keys):
            raise ValueError("Repeated site and date")
        self.rows = rows
        self.site = np.unique([s for s, _ in keys], return_inverse=True)[1]
        self.day = np.array([d for _, d in keys], dtype="datetime64[D]")
        self.y = np.array([count(r["count"]) for r in rows], dtype=float)
        month = self.day.astype("datetime64[M]").astype(int)
        weekday = (self.day.astype(int) + 3) % 7
        self.strata = np.unique(np.column_stack((self.site, month, weekday)), axis=0, return_inverse=True)[1]

    def column(self, name):
        return np.array([number(r[name]) for r in self.rows], dtype=float)

    def totals(self, mask):
        return dict(days=int(mask.sum()), admissions=int(self.y[mask].sum()),
                    sites=int(np.unique(self.site[mask]).size), dates=int(np.unique(self.day[mask]).size))


def sandwich_part(scores, groups):
    _, labels = np.unique(groups, return_inverse=True, axis=0)
    totals = np.zeros((1 + labels.max(), scores.shape[1]))
    np.add.at(totals, labels, scores)
    return totals.T @ totals


def unresolved_count_fit(x, y, start, group):
    """Check log count ratios independently of the likelihood iteration's stopping error."""
    if np.any(y == 0):
        return False
    base = y[start][group]
    logs = np.sign(y - base) * np.log1p(np.abs(y - base) / np.minimum(y, base))
    differences = x - x[start][group]
    if x.shape[1] == 1:
        return unresolved_one_term_fit(differences[:, 0], logs)
    scale = np.max(np.abs(differences), axis=0)
    if np.any(scale == 0):
        return True
    design = differences / scale
    try:
        slope, _, rank, _ = np.linalg.lstsq(design, logs, rcond=None)
    except np.linalg.LinAlgError:
        return True
    if rank < x.shape[1]:
        return True
    residual = np.linalg.norm(logs - design @ slope, ord=np.inf)
    size = np.max(np.abs(logs)) + np.linalg.norm(design, ord=np.inf) * np.max(np.abs(slope))
    return residual <= 16 * x.shape[1] * np.finfo(float).eps * size


def effect(model, contrast):
    if model.get("beta") is None:
        return dict(status="not_estimable", reason=model["reason"], ratio=None, ci=None, p=None)
    v = np.array(contrast, dtype=float)
    log_effect = float(v @ model["beta"])
    result = dict(status="estimate_only", log_ratio=log_effect, ratio=None, ci=None, p=None)
    try:
        result["ratio"] = exp(log_effect)
        if result["ratio"] == 0:
            raise OverflowError
        if not model["valid_covariance"]:
            if model.get("uncertainty_issue"):
                result["reason"] = model["uncertainty_issue"]
            return result
        variance = float(v @ model["covariance"] @ v)
        if not isfinite(variance) or variance <= 0:
            return result
        se = sqrt(variance)
        lo, hi = log_effect - Z95 * se, log_effect + Z95 * se
        interval = [exp(lo), exp(hi)]
        pct = [100 * expm1(lo), 100 * expm1(hi)]
        if interval[0] == 0 or not all(isfinite(x) for x in pct):
            raise OverflowError
        result.update(status="estimated", se=se, ci=interval, p=erfc(abs(log_effect / se) / sqrt(2)),
                      percent=100 * expm1(log_effect), percent_ci=pct)
    except OverflowError:
        result.update(status="unrepresentable", ci=None, p=None)
    return result


def fit(panel, columns, *, eligible=None, policy="secondary", binary=False, stations=None):
    """One conditional likelihood. Daily linear/split and secondary fits have different inference gates."""
    design = np.column_stack(columns).astype(float)
    if design.shape[0] != len(panel.rows) or np.isinf(design).any():
        raise ValueError("Invalid or unaligned design")
    complete = np.isfinite(design).all(axis=1)
    if eligible is not None:
        complete &= eligible
    if binary and not np.isin(design[complete, 0], [0, 1]).all():
        raise ValueError("Expected a binary contrast")
    result = dict(sample=panel.totals(complete), informative_sets=0, informative_days=0,
                  informative_admissions=0, beta=None, covariance=None, valid_covariance=False)

    def unavailable(reason):
        result.update(status="not_estimable", reason=reason)
        return result

    if binary:
        result["complete_groups"] = [panel.totals(complete & (design[:, 0] == i)) for i in (0, 1)]
        result["informative_groups"] = [dict(days=0, admissions=0) for _ in (0, 1)]
        result["sparse_support"] = True
    if not complete.any():
        return unavailable("no_complete_days")
    selected = np.flatnonzero(complete)
    idx = selected[np.argsort(panel.strata[selected], kind="stable")]
    start = np.r_[0, np.flatnonzero(np.diff(panel.strata[idx])) + 1]
    sizes = np.diff(np.r_[start, idx.size])
    low, high = np.minimum.reduceat(design[idx], start), np.maximum.reduceat(design[idx], start)
    totals = np.add.reduceat(panel.y[idx], start)
    variable = np.any(high > low, axis=1)
    keep = variable & (totals > 0)
    result.update(zero_event_sets=int((totals == 0).sum()), constant_positive_sets=int((~variable & (totals > 0)).sum()),
                  informative_sets=int(keep.sum()))
    if not keep.any():
        return unavailable("no_within_set_information")
    idx = idx[np.repeat(keep, sizes)]
    sizes, totals = sizes[keep], totals[keep]
    start = np.r_[0, np.cumsum(sizes)[:-1]]
    group = np.repeat(np.arange(len(start)), sizes)
    x, y = design[idx], panel.y[idx]
    result.update(informative_days=len(y), informative_admissions=int(y.sum()),
                  informative_sites=int(np.unique(panel.site[idx]).size), informative_dates=int(np.unique(panel.day[idx]).size))
    if binary:
        result["informative_groups"] = [dict(days=int((x[:, 0] == i).sum()),
                                             admissions=int(y[x[:, 0] == i].sum())) for i in (0, 1)]
        smallest = min(g["admissions"] for g in result["informative_groups"])
        result["sparse_support"] = len(start) < 10 or smallest < 10
        if smallest == 0:
            return unavailable("separation")
    p = x.shape[1]
    if policy == "secondary":
        x = x - (np.add.reduceat(x, start) / sizes[:, None])[group]
        if np.linalg.matrix_rank(x) < p:
            return unavailable("collinear_within_sets")
        for col in x.T:
            event = y > 0
            for extreme in (np.minimum, np.maximum):
                if np.all(col[event] == extreme.reduceat(col, start)[group[event]]):
                    return unavailable("separation")
    elif policy not in ("daily", "spline"):
        raise ValueError("Unknown inference policy")

    def moments(b, derivatives):
        eta = x @ b
        eta -= np.maximum.reduceat(eta, start)[group]
        weight = np.exp(eta)
        norm = np.add.reduceat(weight, start)
        likelihood = float(y @ eta - totals @ np.log(norm))
        if not derivatives:
            return likelihood
        prob = weight / norm[group]
        centered = x - np.add.reduceat(x * prob[:, None], start)[group]
        mean_count = totals[group] * prob
        scores = (y - mean_count)[:, None] * centered
        info = centered.T @ (centered * mean_count[:, None])
        return likelihood, scores, info

    b = np.zeros(p)
    try:
        for iteration in range(1, 61):
            ll, scores, info = moments(b, True)
            if not np.isfinite(info).all() or np.linalg.matrix_rank(info) < p:
                return unavailable("singular_information")
            delta = np.linalg.solve(info, scores.sum(axis=0))
            if not np.isfinite(delta).all():
                return unavailable("nonfinite_step")
            if np.max(np.abs(delta)) <= 1e-9:
                break
            slack = (1e-13 if policy == "secondary" else 1e-12) * max(1., abs(ll))
            for power in range(24):
                trial = b + np.ldexp(delta, -power)
                if moments(trial, False) >= ll - slack:
                    b = trial
                    break
            else:
                return unavailable("no_likelihood_ascent")
        else:
            return unavailable("no_convergence")
        bread = np.linalg.inv(info)
        site, day = panel.site[idx], panel.day[idx].astype(int)
        meat = sandwich_part(scores, site) + sandwich_part(scores, day) - scores.T @ scores
        cov = bread @ meat @ bread
        cov = (cov + cov.T) * 0.5
        finite = bool(np.isfinite(cov).all())
        n = min(result["informative_sites"], result["informative_dates"])
        smallest = np.linalg.eigvalsh(cov)[0] if finite else -np.inf
        ok = (n > p and smallest > 0) if policy == "daily" else (finite and n >= 2 and smallest >= -1e-12 * np.linalg.norm(cov))
        unresolved = unresolved_count_fit(x, y, start, group)
        if unresolved:
            ok = False
            result["uncertainty_issue"] = "exact_fit_or_numerically_unresolved_count_residuals"
        result.update(status="estimated" if ok else "estimate_only", iterations=iteration, beta=b.tolist(),
                      covariance=cov.tolist() if finite and not unresolved and (ok or policy == "spline") else None,
                      valid_covariance=bool(ok))
        if stations is not None:
            if p != 1:
                raise ValueError("Alternate station/week covariance requires one term")
            station = np.asarray(stations)[idx]
            week = (day + 3) // 7
            pairs = np.column_stack((np.unique(station, return_inverse=True)[1], week))
            variance = float((bread @ (sandwich_part(scores, station) + sandwich_part(scores, week)
                                       - sandwich_part(scores, pairs)) @ bread)[0, 0])
            enough = min(np.unique(station).size, np.unique(week).size) >= 2
            result["station_week"] = effect(dict(beta=b.tolist(), covariance=[[variance]],
                                                  uncertainty_issue=result.get("uncertainty_issue"),
                                                  valid_covariance=bool(not unresolved and enough and isfinite(variance) and variance > 0)), [1])
    except (FloatingPointError, np.linalg.LinAlgError):
        return unavailable("numerical_failure")
    return result
