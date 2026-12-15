import importlib.util
import json
from datetime import date, timedelta
from pathlib import Path
import unittest

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("pressure",ROOT/"pressure.py")
p=importlib.util.module_from_spec(spec)
spec.loader.exec_module(p)

class PressureTests(unittest.TestCase):
    def test_fall_direction_and_unit(self):
        self.assertEqual(p.daily_fall(10001,9998),3)
        self.assertEqual(p.daily_fall(9998,10001),-3)
    def test_missing_day(self):
        self.assertIsNone(p.daily_fall(None,9998))
    def test_invalid_unit(self):
        with self.assertRaises(ValueError): p.metrics([1001.1,1000])
    def test_threshold_equality_and_order(self):
        sample=json.loads((ROOT/"examples/artificial.json").read_text())
        m=p.metrics(sample["pressure_tenths"])
        self.assertEqual((m["max_fall"],m["range"],m["first_fall"]),(180,180,0))
        self.assertEqual((m["first_at_least_18"],m["any_at_least_18"]),(False,True))
    def test_threshold_below(self):
        self.assertFalse(p.metrics([10179,10000])["any_at_least_18"])
    def test_first_equality(self):
        self.assertTrue(p.metrics([10180,10000])["first_at_least_18"])
    def test_rise_only(self):
        m=p.metrics([10000,10040,10100,10200])
        self.assertEqual((m["max_fall"],m["range"],m["fixed_fall"]["3"]),(0,200,0))
    def test_fixed_interval(self):
        m=p.metrics([10000-i for i in range(25)])
        self.assertEqual(m["fixed_fall"],{"3":3,"6":6,"12":12,"24":24})
    def test_midnight(self):
        self.assertEqual(p.jst_reading(date(2035,1,1),24),p.jst_reading(date(2035,1,2),0))
    def test_invalid_hour(self):
        with self.assertRaises(ValueError): p.jst_reading(date(2035,1,2),25)
    def test_independent_complete_windows(self):
        day=date(2035,1,6)
        end=p.jst_reading(day,0)
        obs={end-timedelta(hours=i):10000 for i in range(1,121)}
        obs[end]=7000
        obs[end-timedelta(hours=25)]=None
        self.assertEqual(p.complete_window(obs,day,24)["max_fall"],0)
        self.assertIsNone(p.complete_window(obs,day,48))
        self.assertFalse(all(p.complete_window(obs,day,w) is not None for w in (24,72,96)))
    def test_zero_days_and_variation(self):
        self.assertTrue(p.informative_stratum([0,3],[0,2]))
        self.assertFalse(p.informative_stratum([0,0],[0,2]))
        self.assertFalse(p.informative_stratum([0,3],[2,2]))
    def test_missing_before_selection(self):
        self.assertFalse(p.informative_stratum([1,0,0],[None,1,3]))
    def test_invalid_counts(self):
        with self.assertRaises(ValueError): p.informative_stratum([0,-1],[0,2])

if __name__=="__main__":
    unittest.main()
