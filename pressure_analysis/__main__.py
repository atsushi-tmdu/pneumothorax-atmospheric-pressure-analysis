"""Local entry points for analysis-ready inputs and aggregate displays."""
import argparse
import json
from pathlib import Path
import sys

from . import daily, daily_windows, display, hourly
from .inputs import validate


def read_json(stream):
    def object_pairs(items):
        result=dict(items)
        if len(result)!=len(items):
            raise ValueError("Duplicate JSON field")
        return result
    def invalid_constant(value):
        raise ValueError("Use null for missing values")
    return json.load(stream, object_pairs_hook=object_pairs, parse_constant=invalid_constant)


def analyze(name, payload):
    validate(name,payload)
    origin=payload["origin"]
    if name=="daily":
        result=daily.analyze(payload["rows"],payload.get("quartiles_hpa"),payload.get("histogram_edges_hpa"))
    elif name=="profiles":
        result=daily.profile_models(payload["profiles"])
    elif name=="daily-windows":
        result=daily_windows.analyze(payload)
    elif name=="hourly":
        result=hourly.analyze(payload["rows"])
    else:
        raise ValueError("Unknown analysis")
    return dict(origin=origin,analysis=name,results=result)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest="mode",required=True)
    for name in ("daily","profiles","daily-windows","hourly"):
        sub=commands.add_parser(name)
        sub.add_argument("input",help="Local JSON input file or - for standard input")
        sub.add_argument("--output",type=Path,help="New local JSON output file (default: standard output)")
    render=commands.add_parser("display")
    render.add_argument("input",help="Canonical daily or hourly result JSON")
    render.add_argument("directory",help="New directory for SVG and CSV files")
    args=parser.parse_args()
    try:
        if args.input=="-":
            payload=read_json(sys.stdin)
        else:
            with Path(args.input).open(encoding="utf-8") as stream:
                payload=read_json(stream)
        if args.mode=="display":
            display.render(payload,args.directory)
        else:
            raw=json.dumps(analyze(args.mode,payload),allow_nan=False,separators=(",",":"))+"\n"
            if args.output is None:
                sys.stdout.write(raw)
            else:
                with args.output.open("x",encoding="utf-8") as stream:
                    stream.write(raw)
    except (ValueError,TypeError,KeyError,OverflowError,OSError) as exc:
        parser.exit(2,f"{type(exc).__name__}: {exc}\n")


if __name__=="__main__":
    main()
