from fractions import Fraction
import importlib.util
import json
import math
from pathlib import Path
import unittest

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("linear",ROOT/"linear_model.py")
m=importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
def sample():
    return json.loads((ROOT/"examples/linear.json").read_text())

class LinearTests(unittest.TestCase):
    def test_closed_form_binary_slope(self):
        actual=m.fit(sample())
        self.assertAlmostEqual(actual["log_ratio_per_hpa"],math.log(19/7),places=9)
        self.assertEqual((actual["informative_sets"],actual["informative_site_days"]),(3,12))
    def test_two_way_uncertainty(self):
        # Two equal opportunity days per exposure within each site. Row scores
        # follow directly from the binomial MLE 19/26 and the site total.
        p=Fraction(19,26)
        scores=[]
        for counts in ([0,4,1,2],[3,1,2,3],[1,4,0,5]):
            scores.append([(x-p)*(y-sum(counts)*(p if x else 1-p)/2) for x,y in zip([0,1,0,1],counts)])
        meat=sum(sum(row)**2 for row in scores)+sum(sum(col)**2 for col in zip(*scores))-sum(u*u for row in scores for u in row)
        expected=meat/(26*p*(1-p))**2
        self.assertAlmostEqual(m.fit(sample())["variance"],float(expected),places=9)
    def test_missing_and_uninformative(self):
        rows=sample()
        rows.append(dict(site="ARTIFICIAL_D",day=rows[0]["day"],count=8,fall_hpa=None))
        self.assertEqual(m.fit(rows),m.fit(rows[:-1]))
    def test_duplicate(self):
        rows=sample()
        with self.assertRaises(ValueError): m.fit(rows+rows[:1])
    def test_separation(self):
        rows=sample()
        for row in rows: row["count"]=row["fall_hpa"]
        with self.assertRaises(ValueError): m.fit(rows)
    def test_uncertainty_with_single_site(self):
        self.assertIsNone(m.fit(sample()[:4])["ci95_per_10_hpa"])
