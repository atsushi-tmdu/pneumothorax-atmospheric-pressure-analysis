"""Create artificial analysis-ready JSON using arbitrary integer patterns, dates and a fixed seed."""
from datetime import date, timedelta
import json
import random
import sys

from pressure_analysis import daily_windows, hourly
from pressure_analysis.matched import Panel


def make(mode):
    if mode not in {"daily","profiles","daily-windows","hourly"}:
        raise ValueError("Choose daily, profiles, daily-windows or hourly")
    rng = random.Random(60117)
    rows = []
    for site in range(8):
        for day in range(42):
            i = 42*site + day
            r = dict(site="ARTIFICIAL_"+chr(65+site), day=(date(2035,1,1)+timedelta(days=day)).isoformat(),
                     count=rng.randrange(6))
            fall = (i*11+site*day)%27 - 13
            if mode in ("daily","profiles"):
                r["fall_hpa"] = None if i%34==0 else fall
                if mode == "profiles":
                    r.update(main_period=day<36, stable_support=(site+day//14)%4!=0,
                             linked_count=max(0,r["count"]-int(i%3==0)), stable_count=max(0,r["count"]-int(i%4==0)))
            elif mode=="daily-windows":
                start = 700+(3*i+day*site)%29
                r.update(start_hpa=start if i%34 else None, end_hpa=start-fall,
                         fall24=fall if i%34 else None, fall72=(i*5+day)%43-20 if i%34 and i%17 else None,
                         fall96=(i*7+site)%53-26 if i%34 and i%17 and i%9 else None)
                r.update(drop96=(i*3)%36 if r["fall96"] is not None else None,
                         rise72=(i*11)%28 if r["fall72"] is not None else None,
                         range96=(i*5)%44 if r["fall96"] is not None else None)
            else:
                r.update(prior_days=5 if i%19 else i%5, station_group="ARTIFICIAL_GROUP_"+chr(65+site%4),
                         temperature96_c=None if i%11==0 else (i*7)%37, series={})
                for offset,name in enumerate(("station","sea_level")):
                    amplitude=30+(i*23+offset*7)%335
                    clock=[7300+t%9+rng.randrange(amplitude) for t in range(120)]
                    if (i+offset)%17==0: clock[44]=None
                    if (i+offset)%29==0: clock[-8]=None
                    windows={str(w):hourly.window_record(clock[-w:]) for w in hourly.WIDTHS}
                    windows.update(middle_48=hourly.window_record(clock[-72:-24]), earliest_48=hourly.window_record(clock[:48]))
                    r["series"][name]=windows
            rows.append(r)
    payload = {"origin":"artificial", "rows":rows}
    if mode=="daily":
        payload.update(quartiles_hpa=[-4,4], histogram_edges_hpa=[-15,-10,-5,0,5,10,15])
    elif mode=="daily-windows":
        payload["calibration"]=daily_windows.calibration(Panel(rows))
    elif mode=="profiles":
        del payload["rows"]
        payload["profiles"]={"primary":rows}
        for j,name in enumerate(("quality","location_history","distance","station_tie")):
            payload["profiles"][name]=[
                {**{k:r[k] for k in ("site","day","count","main_period")},
                 "fall_hpa":None if i%(13+j)==0 else r["fall_hpa"]} for i,r in enumerate(rows)]
    return payload


if __name__=="__main__":
    if len(sys.argv)!=2:
        raise SystemExit("Provide the example analysis name")
    json.dump(make(sys.argv[1]),sys.stdout,allow_nan=False,separators=(",",":"))
    print()
