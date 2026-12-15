"""Artificial controls for precision of inference and physical bounds within one 96-reading window."""
from fractions import Fraction
from math import exp, isclose, log, nextafter, sqrt
import unittest
from unittest.mock import patch

import linear_model
from pressure_analysis import daily, hourly
from pressure_analysis.inputs import validate
from pressure_analysis.matched import Panel, effect, fit


DAYS = ("2035-01-01", "2035-01-08", "2035-01-15", "2035-01-22")
Z95 = 1.959963984540054


def panel(counts, exposure=(0, 10, 0, 10)):
    return [
        {"site": f"ARTIFICIAL_GROUP_{s}", "day": day, "fall_hpa": x, "count": y}
        for s, group in enumerate(counts)
        for day, x, y in zip(DAYS, exposure, group, strict=True)
    ]


def hand_variance(counts):
    """Exact sandwich for two unexposed and two exposed opportunities per group."""
    total = sum(map(sum, counts))
    exposed = sum(group[1] + group[3] for group in counts)
    p = Fraction(exposed, total)
    scores = [[(x - p) * (y - sum(group) * (p if x else 1 - p) / 2)
               for x, y in zip((0, 1, 0, 1), group)] for group in counts]
    meat = (sum(sum(row) ** 2 for row in scores) + sum(sum(col) ** 2 for col in zip(*scores))
            - sum(s ** 2 for row in scores for s in row))
    return p / (1 - p), meat / (total * p * (1 - p)) ** 2


class ExactFitInferenceTests(unittest.TestCase):
    def test_exact_positive_counts_in_both_daily_fits(self):
        for k in (1, 2, 3):
            with self.subTest(k=k):
                rows = panel([[1, k, 1, k]] * 4)
                scalar = linear_model.fit(rows)
                model = daily.analyze(rows, [-2, 3])["linear"]
                self.assertEqual((scalar["status"], scalar["variance"], scalar["ci95_per_10_hpa"]),
                                 ("estimate_only", None, None))
                self.assertTrue(scalar["uncertainty_issue"])
                self.assertAlmostEqual(scalar["ratio_per_10_hpa"], k, places=7)
                self.assertEqual((model["status"], model["covariance"]), ("estimate_only", None))
                self.assertTrue(model["uncertainty_issue"])
                for e in (model["per_10_hpa"], model["iqr"]["effect"]):
                    self.assertEqual((e["status"], e["ci"], e["p"], e["reason"]),
                                     ("estimate_only", None, None, model["uncertainty_issue"]))
                self.assertAlmostEqual(model["per_10_hpa"]["ratio"], k, places=7)

    def check_positive(self, counts, expected_ratio, expected_variance, interval):
        # The two count matrices below are explicit artificial constructions.
        # The fraction is on the log ratio scale per 10 hPa.
        self.assertEqual(hand_variance(counts), (expected_ratio, expected_variance))
        rows = panel(counts)
        scalar = linear_model.fit(rows)
        model = daily.analyze(rows)["linear"]
        e = model["per_10_hpa"]
        self.assertEqual((scalar["status"], model["status"], e["status"]), ("estimated",) * 3)
        self.assertIsNotNone(e["p"])
        for var in (scalar["variance"], model["covariance"][0][0]):
            self.assertTrue(isclose(var * 100, float(expected_variance), rel_tol=1e-8, abs_tol=0))
        for ratio, ci in ((scalar["ratio_per_10_hpa"], scalar["ci95_per_10_hpa"]), (e["ratio"], e["ci"])):
            self.assertTrue(isclose(ratio, float(expected_ratio), rel_tol=1e-8))
            self.assertEqual([f"{v:.7f}" for v in ci], interval)
            for bound, sign in zip(ci, (-1, 1)):
                exact = exp(log(float(expected_ratio)) + sign * Z95 * sqrt(float(expected_variance)))
                self.assertTrue(isclose(bound, exact, rel_tol=1e-8))

    def test_ratio_nine_fourths_and_exact_sandwich(self):
        self.check_positive([[91, 140, 13, 94], [92, 148, 12, 86]], Fraction(9, 4),
                            Fraction(17221, 109512), ["1.0342803", "4.8947079"])

    def test_resolved_positive_small_variance(self):
        self.check_positive([[401, 800, 399, 800]] * 2, Fraction(2),
                            Fraction(100, 64000000), ["1.9951061", "2.0049059"])

    def test_scaled_and_reordered_nonbinary_exact_fit(self):
        rows = panel([[4, 2, 1, 8], [12, 6, 3, 24], [20, 10, 5, 40], [28, 14, 7, 56]],
                     (30, 20, 10, 40))
        for ordered in (rows, rows[::-1]):
            with self.subTest(reversed=ordered is not rows):
                self.assertIsNone(linear_model.fit(ordered)["ci95_per_10_hpa"])
                self.assertIsNone(daily.analyze(ordered)["linear"]["per_10_hpa"]["p"])

    def test_multiterm_reference_and_alternate_clusters(self):
        rows = panel([[3, 1, 2, 4]] * 4, (-10, 0, 10, 20))
        split = daily.analyze(rows)["split"]
        for name in ("fall_per_hpa", "rise_per_hpa"):
            self.assertEqual((split[name]["status"], split[name]["ci"], split[name]["p"]),
                             ("estimate_only", None, None))
        rows = panel([[1, 2, 4, 8]] * 4, (0, 1, 2, 3))
        spline = daily.analyze(rows)["spline"]
        self.assertIsNone(spline["nonlinear_test"]["p"])
        for point in spline["curve"]:
            self.assertEqual(point["ci"], [1, 1] if point["fall_hpa"] == 0 else None)
        p = Panel(rows)
        m = fit(p, [p.column("fall_hpa")], stations=p.site)
        for e in (effect(m, [1]), m["station_week"]):
            self.assertEqual((e["status"], e["p"], e["ci"]), ("estimate_only", None, None))

    def test_nonfinite_contrast_variance_is_unavailable(self):
        for v in (float("nan"), float("inf")):
            e = effect(dict(beta=[0.1], valid_covariance=True, covariance=[[v]]), [1])
            self.assertEqual((e["status"], e["ci"], e["p"]), ("estimate_only", None, None))


def independent_window(clock):
    """Enumerate ordered pairs on invented integer tenths, independently of window_record."""
    changes = [a - b for i, a in enumerate(clock) for b in clock[i + 1:]]
    measures = dict(first_fall=clock[0] - min(clock), first_rise=max(clock) - clock[0],
                    end_minus_start=clock[-1] - clock[0], range=max(clock) - min(clock),
                    fall=max(0, max(changes)), rise=max(0, -min(changes)))
    for lag in (3, 6, 12, 24):
        measures[f"fall_{lag}h"] = max(0, max(a - b for a, b in zip(clock, clock[lag:])))
    return {key: v / 10 for key, v in measures.items()}


def hourly_row(day, station, sea=None, history=4):
    def windows(w):
        return {"24": None, "48": None, "72": None, "96": w, "120": None,
                "middle_48": None, "earliest_48": None}
    return dict(site="ARTIFICIAL_CLOCK", day=day, count=1, prior_days=history, station_group=None,
                temperature96_c=None, series={"station": windows(station), "sea_level": windows(sea)})


class SameWindowBoundsTests(unittest.TestCase):
    def assert_refused(self, w, field, value):
        for series in ("station", "sea_level"):
            with self.subTest(series=series, field=field, value=value):
                rows = [hourly_row(DAYS[0], w, w)]
                rows[0]["series"][series]["96"] = {**w, field: value}
                with self.assertRaises(ValueError):
                    validate("hourly", dict(origin="artificial", rows=rows))
                with patch.object(hourly, "fit", side_effect=AssertionError("Invalid input reached a model")):
                    with self.assertRaises(ValueError):
                        hourly.analyze(rows)

    def test_endpoint_lower_bound_on_first_fall(self):
        w = independent_window([10180] + [10000] * 95)
        self.assertEqual((w["first_fall"], w["end_minus_start"]), (18, -18))
        for value in (17.9, nextafter(18.0, 0.0)):
            self.assert_refused(w, "first_fall", value)

    def test_fixed_interval_lower_bound_on_any_fall(self):
        w = independent_window([10000, 10180] + [10000] * 94)
        self.assertEqual((w["first_fall"], w["fall_3h"]), (0, 18))
        for value in (17.9, nextafter(18.0, 0.0)):
            self.assert_refused(w, "fall", value)

    def test_all_four_same_window_lags_are_positive_part(self):
        w = independent_window([10000, 10179] + [10000] * 94)
        for lag in (3, 6, 12, 24):
            field = f"fall_{lag}h"
            for impossible in (-0.1, 18.0):
                self.assert_refused(w, field, impossible)

    def test_correct_clocks_and_shared_support(self):
        a = [10180] + [10000] * 95
        b = [10000, 10180] + [10000] * 94
        below = [10179] + [10000] * 95
        for clock in (a, b, below):
            self.assertEqual(hourly.window_record(clock), independent_window(clock))
        first, any_only, low = map(independent_window, (a, b, below))
        rows = [hourly_row(DAYS[0], first, any_only), hourly_row(DAYS[1], any_only, low),
                hourly_row(DAYS[2], low, None), hourly_row(DAYS[3], first, first, history=3)]
        # A true decline outside the last 96 readings does not constrain that shorter window.
        rows[0]["series"]["sea_level"]["120"] = independent_window([10600] * 24 + b)
        result = hourly.analyze(rows)
        for series, expected in (("station", (3, 1, 2, 1)), ("sea_level", (2, 0, 1, 1))):
            summary = result[series]["threshold96"]
            self.assertEqual(tuple(summary[k] for k in ("complete_days", "first_days", "any_days", "additional_days")),
                             expected)


if __name__ == "__main__":
    unittest.main()
