"""Render numeric analysis output into standalone, labeled SVG and CSV files."""
import csv
from html import escape
from math import isfinite
from pathlib import Path


def table(path, header, rows):
    with path.open("x",encoding="utf-8",newline="") as stream:
        writer=csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def label(x,y,text,anchor="start",size=14):
    return f'<text x="{x:.2f}" y="{y:.2f}" text-anchor="{anchor}" font-family="sans-serif" font-size="{size}">{escape(str(text))}</text>'


def line(x,y,xx,yy,color="#47515a"):
    return f'<line x1="{x:.2f}" y1="{y:.2f}" x2="{xx:.2f}" y2="{yy:.2f}" stroke="{color}"/>'


def point(x,y):
    return f'<circle cx="{x:.2f}" cy="{y:.2f}" r="3" fill="#205b72"/>'


def scale(values, left, right):
    lo,hi=min(values),max(values)
    margin=(hi-lo)*0.06 if hi>lo else max(0.02,abs(lo)*0.05)
    lo-=margin
    hi+=margin
    return lambda x:left+(right-left)*(x-lo)/(hi-lo), lo, hi


def segment(xs,ys,color):
    pairs=" ".join(f"{x:.2f},{y:.2f}" for x,y in zip(xs,ys))
    return f'<polyline points="{pairs}" fill="none" stroke="{color}" stroke-width="2"/>'


def svg(path,title,parts,height):
    raw=(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 800 {height}" role="img">'
         f'<title>{escape(title)}</title><rect width="800" height="{height}" fill="white"/>'
         +label(35,34,title,size=19)+"\n".join(parts)+"</svg>\n")
    with path.open("x",encoding="utf-8") as stream:
        stream.write(raw)


def daily(doc, dest, prefix):
    curve=doc["spline"]["curve"]
    table(dest/"curve.csv",["fall_hPa","count_ratio","lower_95","upper_95"],
          ((p["fall_hpa"],p["ratio"],*(p["ci"] or [None,None])) for p in curve))
    rows=[]
    for term,e in (("Fall per 10 hPa",doc["linear"]["per_10_hpa"]),
                   ("Fall per 1 hPa below zero pressure change",doc["split"]["fall_per_hpa"]),
                   ("Rise per 1 hPa above zero pressure change",doc["split"]["rise_per_hpa"])):
        rows.append((term,e["status"],e["ratio"],*(e["ci"] or [None,None]),e["p"]))
    table(dest/"daily_effects.csv",["contrast","status","count_ratio","lower_95","upper_95","p_value"],rows)
    hist=doc.get("histogram")
    xs=[p["fall_hpa"] for p in curve]
    ys=[1.]+[v for p in curve for v in [p["ratio"],*(p["ci"] or [])] if v is not None and isfinite(v)]
    x,_,_=scale(xs+(hist["edges"] if hist else [])+[0],85,760)
    y,lo,hi=scale(ys,264,65)
    parts=[line(85,y(1),760,y(1),"#999"),line(85,65,85,264),line(85,264,760,264),
           label(83,55,"Count ratio and pointwise 95% CI"),label(75,y(1)+5,"1","end")]
    for k in (lo,hi):
        if abs(y(k)-y(1))>17: parts.append(label(76,y(k)+4,f"{k:.3g}","end"))
    for knot in doc["spline"]["knots"]:
        parts+= [line(x(knot),264,x(knot),269),label(x(knot),286,f"{knot:+g}" if knot else "0","middle")]
    for component,color in (("ratio","#205b72"),("lower","#8199a1"),("upper","#8199a1")):
        chunk_x,chunk_y=[],[]
        for p in curve:
            value=p["ratio"] if component=="ratio" else (p["ci"] or [None,None])[int(component=="upper")]
            if value is None:
                if chunk_x: parts.append(segment(chunk_x,chunk_y,color))
                chunk_x,chunk_y=[],[]
            else:
                chunk_x.append(x(p["fall_hpa"]))
                chunk_y.append(y(value))
        if chunk_x: parts.append(segment(chunk_x,chunk_y,color))
    if not curve: parts.append(label(400,150,"Spline unavailable","middle"))
    height=340
    if hist:
        edges,counts=hist["edges"],hist["counts"]
        table(dest/"histogram.csv",["lower_hPa","upper_hPa","site_days","denominator"],
              ((a,b,c,hist["denominator"]) for a,b,c in zip(edges,edges[1:],counts)))
        maximum=max([1,*counts])
        parts.append(label(85,324,f'Complete site-days per bin (total {hist["denominator"]})'))
        parts.extend([line(85,339,85,405),label(76,344,str(maximum),"end",12),label(76,406,"0","end",12)])
        for a,b,c in zip(edges,edges[1:],counts):
            size=65*c/maximum
            parts.append(f'<rect x="{x(a):.2f}" y="{404-size:.2f}" width="{x(b)-x(a):.2f}" height="{size:.2f}" fill="#97bec9"/>')
        parts.append(line(85,405,760,405))
        for edge in edges:
            parts.append(label(x(edge),423,f"{edge:g}","middle",12))
        height=470
    parts.append(label(423,height-16,"Daily atmospheric pressure fall (hPa)","middle"))
    svg(dest/"daily_curve.svg",prefix+"daily pressure and admissions",parts,height)


def hourly(doc,dest,prefix):
    header=["pressure_series","contrast","complete_days","informative_sets","informative_admissions",
            "exposed_days","count_ratio","lower_95","upper_95","status"]
    rows=[]
    for series,group in doc.items():
        for k,m in group["models"].items():
            if "effect" not in m:
                continue
            e=m["effect"]
            rows.append([series,k,m["sample"]["days"],m["informative_sets"],m["informative_admissions"],
                         m["exposed"]["days"],e["ratio"],*(e["ci"] or [None,None]),e["status"]])
    table(dest/"hourly_effects.csv",header,rows)
    comparisons=[]
    for key,title in (("fall","Maximum directional fall"),("range","Unordered range")):
        for w in (24,48,72,96,120):
            comparisons.append((f"{title} per 10 hPa, {w} h",doc["station"]["models"][str(w)+"_"+key]["effect"]))
    for key,title in (("first_fall_96_ge18","First reading"),("fall_96_ge18","Any earlier reading")):
        comparisons.append((title+" to later reading, ≥18 hPa",doc["station"]["models"][key]["effect"]))
    vals=[1.]+[v for _,e in comparisons for v in [e["ratio"],*(e["ci"] or [])] if v is not None]
    x,lo,hi=scale(vals,365,746)
    parts=[label(360,60,"Count ratio (95% CI)"),line(x(1),75,x(1),369,"#9ba8ae")]
    for i,(title,e) in enumerate(comparisons):
        y=80+25*i
        parts.append(label(18,y+5,title,size=13))
        if e["ci"]: parts.append(line(x(e["ci"][0]),y,x(e["ci"][1]),y,"#205b72"))
        if e["ratio"] is None: parts.append(label(420,y+4,"Unavailable",size=12))
        else: parts.append(point(x(e["ratio"]),y))
    parts+=[line(365,380,746,380),label(x(lo),398,f"{lo:.3g}","middle"),label(x(hi),398,f"{hi:.3g}","middle")]
    if min(x(1)-365,746-x(1))>33: parts.append(label(x(1),398,"1","middle"))
    svg(dest/"hourly_comparisons.svg",prefix+"hourly pressure contrasts",parts,420)
    summary=doc["station"]["threshold96"]
    table(dest/"threshold_support.csv",summary.keys(),[summary.values()])


def validate_threshold_support(group):
    """Check the count identities available in a saved 96-hour aggregate."""
    first = group["models"]["first_fall_96_ge18"]
    any_start = group["models"]["fall_96_ge18"]
    sample = first["sample"]
    if sample != any_start["sample"]:
        raise ValueError("96-hour threshold models have different complete samples")
    for unit in ("days", "admissions"):
        for model in (first, any_start):
            total = model["sample"][unit]
            exposed = model["exposed"][unit]
            unexposed = model["unexposed"][unit]
            if any(type(n) is not int or n < 0 for n in (total, exposed, unexposed)) or exposed + unexposed != total:
                raise ValueError("96-hour threshold counts must partition the complete sample")
        if first["exposed"][unit] > any_start["exposed"][unit]:
            raise ValueError("First-start exposure must be contained in any-start exposure")
    for model in (first, any_start):
        informative = model["informative_admissions"]
        if type(informative) is not int or not 0 <= informative <= sample["admissions"]:
            raise ValueError("Invalid informative-set admission count at 96 hours")
    first_days, any_days = first["exposed"]["days"], any_start["exposed"]["days"]
    expected = dict(complete_days=sample["days"], first_days=first_days, any_days=any_days,
                    additional_days=any_days-first_days, first_informative_admissions=first["informative_admissions"],
                    any_informative_admissions=any_start["informative_admissions"])
    summary = group["threshold96"]
    if summary != expected or not all(type(n) is int for n in summary.values()):
        raise ValueError("96-hour threshold summary disagrees with its two models")


def render(result,directory):
    kind=result["analysis"]
    if kind not in ("daily","hourly"):
        raise ValueError("Display supports daily and hourly result files")
    prefix="Artificial example — " if result["origin"]=="artificial" else "Local analysis — "
    if kind == "hourly":
        for series in ("station", "sea_level"):
            validate_threshold_support(result["results"][series])
    dest=Path(directory)
    dest.mkdir(mode=0o700, exist_ok=False)
    (daily if kind=="daily" else hourly)(result["results"],dest,prefix)
