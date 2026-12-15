"""Single-term conditional Poisson fit with site/date clustered uncertainty."""
from collections import defaultdict
from datetime import date
import json
from math import exp, fsum, isfinite, log, log1p, sqrt
from pathlib import Path
import sys

def groups(rows):
    if not isinstance(rows,list):
        raise ValueError("Expected a JSON array")
    seen=set()
    by_set=defaultdict(list)
    for row in rows:
        if not isinstance(row,dict) or set(row)!={"site","day","count","fall_hpa"}:
            raise ValueError("Expected the four fields in site-day.schema.json")
        site=row["site"]
        day=date.fromisoformat(row["day"])
        if day.isoformat()!=row["day"]:
            raise ValueError("Expected YYYY-MM-DD")
        count=row["count"]
        exposure=row["fall_hpa"]
        if not isinstance(site,str) or not site or (site,day) in seen or type(count) is not int or count<0:
            raise ValueError("Invalid site-day or count")
        seen.add((site,day))
        if exposure is None:
            continue
        if type(exposure) not in (int,float) or not isfinite(exposure):
            raise ValueError("Invalid fall_hpa")
        by_set[site,day.year,day.month,day.weekday()].append((site,day,count,exposure))
    return [g for g in by_set.values() if any(r[2] for r in g) and len({r[3] for r in g})>1]

def evaluate(strata, beta):
    loglik=score=information=0.0
    contributions=[]
    for group in strata:
        total=sum(r[2] for r in group)
        top=max(beta*r[3] for r in group)
        weights=[exp(beta*r[3]-top) for r in group]
        weight_sum=fsum(weights)
        mean=fsum(w*r[3] for w,r in zip(weights,group))/weight_sum
        for (site,day,y,x),w in zip(group,weights):
            mu=total*w/weight_sum
            u=(y-mu)*(x-mean)
            score+=u
            information+=mu*(x-mean)**2
            loglik+=y*(beta*x-top-log(weight_sum))
            contributions.append((site,day,u))
    return loglik,score,information,contributions

def unresolved_one_term_fit(differences, log_ratios):
    """Can a single slope explain all within-set log count ratios to floating precision?"""
    pivot = max(range(len(differences)), key=lambda i: abs(differences[i]))
    span = differences[pivot]
    if span == 0:
        return all(value == 0 for value in log_ratios)
    pivot_log = log_ratios[pivot]
    error = max(abs(observed - (delta / span) * pivot_log)
                for delta, observed in zip(differences, log_ratios))
    scale = max(map(abs, log_ratios)) + abs(pivot_log)
    return error <= 16 * sys.float_info.epsilon * scale


def counts_compatible_with_slope(strata):
    if any(row[2] == 0 for group in strata for row in group):
        return False  # A finite conditional mean is positive on every informative row.
    differences, log_ratios = [], []
    for group in strata:
        _, _, base_count, base_x = min(group, key=lambda row: row[2])
        for _, _, count, x in group:
            differences.append(x - base_x)
            log_ratios.append(log1p((count - base_count) / base_count))
    return unresolved_one_term_fit(differences, log_ratios)


def fit(rows):
    strata=groups(rows)
    if not strata:
        raise ValueError("No informative matched sets")
    for extreme in (min,max):
        if all(all(r[3]==extreme(v[3] for v in g) for r in g if r[2]) for g in strata):
            raise ValueError("No finite slope")
    beta=0.
    for _ in range(60):
        likelihood,score,info,scores=evaluate(strata,beta)
        if not isfinite(info) or info <= 0:
            raise ValueError("No finite positive information")
        step=score/info
        if not isfinite(step):
            raise ValueError("No finite slope step")
        if abs(step)<1e-10:
            break
        for _ in range(24):
            if evaluate(strata,beta+step)[0]>=likelihood-1e-13*max(1,abs(likelihood)):
                beta+=step
                break
            step/=2
        else: raise ValueError("No likelihood ascent")
    else: raise ValueError("Slope did not converge")
    sites=defaultdict(float)
    days=defaultdict(float)
    for site,day,u in scores:
        sites[site]+=u
        days[day]+=u
    meat=fsum(u*u for u in sites.values())+fsum(u*u for u in days.values())-fsum(u*u for _,_,u in scores)
    variance = None
    interval = None
    issue = None
    if min(len(sites), len(days)) < 2:
        issue = "insufficient_clusters"
    else:
        candidate_variance = meat / (info * info)
        if not isfinite(candidate_variance) or candidate_variance <= 0:
            issue = "nonpositive_or_nonfinite_two_way_variance"
        elif counts_compatible_with_slope(strata):
            issue = "exact_fit_or_numerically_unresolved_count_residuals"
        else:
            variance = candidate_variance
            interval = [exp(10 * (beta + z * sqrt(variance))) for z in (-1.959963984540054, 1.959963984540054)]
    return {"status": "estimated" if issue is None else "estimate_only", "uncertainty_issue": issue,
            "log_ratio_per_hpa":beta,"variance":variance,"ratio_per_10_hpa":exp(10*beta),"ci95_per_10_hpa":interval,
            "informative_sets":len(strata),"informative_site_days":len(scores)}

if __name__=="__main__":
    if len(sys.argv)!=2: raise SystemExit("Supply a local JSON array of site-day rows")
    with Path(sys.argv[1]).open(encoding="utf8") as f: rows=json.load(f)
    print(json.dumps(fit(rows),sort_keys=True,allow_nan=False))
