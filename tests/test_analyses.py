"""Independent known answers and boundary cases on invented inputs."""
from datetime import date,timedelta
from fractions import Fraction
import json
import math
from pathlib import Path
import unittest
import numpy as np

from examples.make_inputs import make
from pressure_analysis import daily,daily_windows,hourly
from pressure_analysis.matched import Panel,effect,fit
from pressure_analysis.__main__ import read_json
from pressure_analysis.inputs import validate
from io import StringIO

EXAMPLES=Path(__file__).resolve().parents[1]/"examples"


class DailyTests(unittest.TestCase):
    def test_closed_form_ratio_and_variance(self):
        rows=json.loads((EXAMPLES/"linear.json").read_text())
        result=daily.analyze(rows,[0,1])
        model=result["linear"]
        p=Fraction(19,26)
        cell=[]
        for j in range(0,12,4):
            obs=rows[j:j+4]
            total=sum(r["count"] for r in obs)
            cell.append([(r["fall_hpa"]-p)*(r["count"]-total*(p if r["fall_hpa"] else 1-p)/2) for r in obs])
        meat=sum(sum(u)**2 for u in cell)+sum(sum(u)**2 for u in zip(*cell))-sum(x*x for u in cell for x in u)
        self.assertAlmostEqual(model["beta"][0],math.log(19/7))
        self.assertAlmostEqual(model["covariance"][0][0],float(meat/(26*p*(1-p))**2))
        self.assertAlmostEqual(model["iqr"]["effect"]["ratio"],19/7)
    def test_spline_reference_and_linear_tails(self):
        h=lambda x: float(daily.nonlinear(x,daily.KNOTS,0))
        self.assertEqual(h(0),0)
        self.assertAlmostEqual(h(-30)-h(-40),h(-20)-h(-30))
        self.assertAlmostEqual(h(30)-h(20),h(20)-h(10))
        data=make("daily")
        result=daily.analyze(data["rows"])
        zero=next(v for v in result["spline"]["curve"] if v["fall_hpa"]==0)
        self.assertEqual((zero["ratio"],zero["ci"]),(1.,[1.,1.]))
    def test_histogram_includes_constant_stratum_and_null_rule(self):
        rows=[dict(site="ARTIFICIAL_X",day=(date(2040,1,2)+timedelta(days=i)).isoformat(),fall_hpa=x,count=0)
              for i,x in enumerate([-1,0,0,1,None])]
        result=daily.analyze(rows,histogram_edges=[-1,0,1])
        self.assertEqual(result["histogram"]["counts"],[1,3])
        self.assertEqual(result["histogram"]["denominator"],4)
        self.assertEqual(result["linear"]["informative_sets"],0)
    def test_out_of_range_histogram_stops(self):
        with self.assertRaises(ValueError):daily.analyze(make("daily")["rows"],histogram_edges=[0,1])
    def test_duplicate_and_invalid_counts(self):
        r=make("daily")["rows"][0]
        for rows in ([r,r],[dict(r,count=-1)],[dict(r,count=True)]):
            with self.assertRaises(ValueError):Panel(rows)
    def test_null_and_nonfinite_differ(self):
        r=make("daily")["rows"][0]
        self.assertTrue(np.isnan(Panel([dict(r,fall_hpa=None)]).column("fall_hpa")[0]))
        with self.assertRaises(ValueError):Panel([dict(r,fall_hpa=float("nan"))]).column("fall_hpa")
    def test_profiles_missing_spatial_panel(self):
        data=make("profiles")["profiles"]
        del data["distance"]
        result=daily.profile_models(data)
        self.assertEqual(len(result),10)
        self.assertEqual(result["distance_main"]["status"],"not_run")
        self.assertGreater(result["primary_extended"]["sample"]["days"],result["primary_main"]["sample"]["days"])
    def test_one_site_and_separation(self):
        rows=json.loads((EXAMPLES/"linear.json").read_text())[:4]
        p=Panel(rows)
        m=fit(p,[p.column("fall_hpa")])
        self.assertIsNone(effect(m,[1])["ci"])
        for r in rows:r["count"]=r["fall_hpa"]
        p=Panel(rows)
        self.assertEqual(fit(p,[p.column("fall_hpa")],binary=True)["reason"],"separation")
    def test_collinearity(self):
        p=Panel(make("daily")["rows"]);x=p.column("fall_hpa")
        self.assertEqual(fit(p,[x,2*x])["reason"],"collinear_within_sets")
    def test_no_information(self):
        self.assertEqual(daily.analyze([])["linear"]["reason"],"no_complete_days")
    def test_json_rejects_duplicate_keys_and_nan(self):
        for raw in ('{"p":1,"p":2}','{"p":NaN}'):
            with self.assertRaises(ValueError):read_json(StringIO(raw))
    def test_schemas_match_all_artificial_inputs(self):
        for command in ("daily","profiles","daily-windows","hourly"):
            validate(command,make(command))
    def test_schema_rejects_extra_fields_and_incomplete_metric_records(self):
        data=make("daily")
        data["rows"][0]["unexpected_column"]=17
        with self.assertRaises(ValueError):validate("daily",data)
        data=make("hourly")
        data["rows"][0]["series"]["station"]["24"]={"range":9}
        with self.assertRaises(ValueError):validate("hourly",data)


class DailyWindowTests(unittest.TestCase):
    def test_holm_unavailable_members_keep_slots(self):
        self.assertEqual(daily_windows.holm_four(dict(a=.01,b=None,c=.03,d=.4)),dict(a=.04,b=None,c=.09,d=.8))
    def test_calibration_change_rejected(self):
        data=make("daily-windows");data["calibration"]["midpoint_median"]+=1
        with self.assertRaises(ValueError):daily_windows.analyze(data)
    def test_common_sample(self):
        data=make("daily-windows")
        result=daily_windows.analyze(data)
        models=result["models"]
        self.assertEqual(models["common96_fall72"]["sample"],models["fall96"]["sample"])
        self.assertEqual(models["common96_fall24"]["sample"],models["fall96"]["sample"])
        self.assertGreater(models["fall24"]["sample"]["days"],models["fall96"]["sample"]["days"])
    def test_support_endpoints(self):
        p=Panel(make("daily")["rows"][:4])
        x=np.array([9.,9.,11.,11.]);f=np.array([0.,10.,0.,10.])
        yes=daily_windows.joint_support(p,x,f,10.)
        self.assertTrue(yes["supported"]);self.assertEqual(yes["envelope"],[0.,10.])
        self.assertFalse(daily_windows.joint_support(p,x,f,0.)["supported"])
        self.assertFalse(daily_windows.joint_support(p,x,f+1,10.)["supported"])
    def test_non_nested_windows_rejected(self):
        data=make("daily-windows")
        data["rows"][0]["fall96"]=1
        with self.assertRaises(ValueError):daily_windows.analyze(data)


class HourlyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows=make("hourly")["rows"]
        cls.result=hourly.analyze(cls.rows)
    def test_fixed_lag_structurally_absent(self):
        short=hourly.window_record(list(range(24)))
        self.assertNotIn("fall_24h",short)
        self.assertEqual((short["rise"],short["end_minus_start"]),(2.3,2.3))
        self.assertEqual(self.result["station"]["models"]["24_fall_24h"]["status"],"structurally_unavailable")
    def test_incomplete_and_reversed_order(self):
        self.assertIsNone(hourly.window_record([0]*23+[None]))
        signal=[5000]*24;signal[2:4]=[5180,4990]
        out=hourly.window_record(signal)
        self.assertEqual((out["fall"],out["range"],out["first_fall"]),(19.,19.,1.))
    def test_equivalent_and_strict_thresholds(self):
        records=[dict(r,series={k:dict(v) for k,v in r["series"].items()}) for r in self.rows[:28]]
        for r in records:
            r["prior_days"]=5
            w=hourly.window_record([2000,2220]+[2000]*94)
            r["series"]["station"]["96"]=w
        m=hourly.analyze(records)["station"]["models"]
        self.assertEqual(m["range_96_ge22"]["exposed"]["days"],len(records))
        self.assertEqual(m["range_96_gt22"]["exposed"]["days"],0)
        self.assertEqual(m["first_fall_96_ge18"]["exposed"]["days"],0)
        self.assertEqual(m["fall_96_ge18"]["exposed"]["days"],len(records))
    def test_temperature_matched_before_adjustment(self):
        mods=self.result["station"]["models"]
        self.assertEqual(mods["96_fall_temperature_subset"]["sample"],mods["96_fall_temperature_adjusted"]["sample"])
        self.assertLess(mods["96_fall_temperature_subset"]["sample"]["days"],mods["96_fall"]["sample"]["days"])
    def test_threshold_support_denominators(self):
        m=self.result["station"]["models"];support=self.result["station"]["threshold96"]
        self.assertEqual(m["fall_96_ge18"]["sample"],m["first_fall_96_ge18"]["sample"])
        self.assertEqual(support["additional_days"],support["any_days"]-support["first_days"])
        self.assertEqual(support["any_informative_admissions"],m["fall_96_ge18"]["informative_admissions"])
    def test_station_week_and_lag_blocks(self):
        m=self.result["station"]["models"]
        self.assertIn("station_week",m["96_fall"])
        self.assertEqual(len(m["lag_blocks"]["block_effects"]),3)
        b=np.array([1.,0.,0.])
        t=hourly.joint(dict(beta=b.tolist(),covariance=np.eye(3).tolist(),valid_covariance=True))
        self.assertAlmostEqual(t["statistic"],1.)
        self.assertAlmostEqual(t["p"],0.8012519569012009)
