"""Regression cases from the audit, using invented counts and hourly readings."""
from datetime import date, timedelta
from io import StringIO
import unittest
from unittest.mock import patch

import linear_model
from pressure_analysis import daily, display, hourly
from pressure_analysis.__main__ import analyze, read_json
from pressure_analysis.inputs import validate


def daily_rows(counts, falls):
    return [
        {"site": "ARTIFICIAL_" + chr(65 + site), "day": (date(2035, 1, 1) + timedelta(weeks=i)).isoformat(),
         "count": count, "fall_hpa": falls[i]}
        for site, values in enumerate(counts) for i, count in enumerate(values)
    ]


def clock(*prefix):
    return hourly.window_record([*prefix, *([prefix[-1]] * (96 - len(prefix)))])


def hourly_row(day, station, *, sea_level=None, prior_days=4, count=1):
    def series(window):
        return {"24": None, "48": None, "72": None, "96": window, "120": None,
                "middle_48": None, "earliest_48": None}

    return {"site": "ARTIFICIAL_WINDOW", "day": day, "count": count, "prior_days": prior_days,
            "station_group": None, "temperature96_c": None,
            "series": {"station": series(station), "sea_level": series(sea_level)}}


class UncertaintyAuditTests(unittest.TestCase):
    def test_zero_variance_preserves_only_the_point_estimate(self):
        rows = daily_rows([[1, 1], [1, 1]], [0, 10])
        result = linear_model.fit(rows)
        self.assertEqual((result["ratio_per_10_hpa"], result["status"]), (1.0, "estimate_only"))
        self.assertEqual(result["uncertainty_issue"], "nonpositive_or_nonfinite_two_way_variance")
        self.assertIsNone(result["variance"])
        self.assertIsNone(result["ci95_per_10_hpa"])
        effect = daily.analyze(rows)["linear"]["per_10_hpa"]
        self.assertEqual((effect["ratio"], effect["ci"], effect["status"]), (1.0, None, "estimate_only"))

    def test_negative_two_way_variance_has_no_interval(self):
        # Site and date score sums both cancel. Their intersection has positive squared scores.
        rows = daily_rows([[2, 0, 2, 0], [0, 2, 0, 2]], [-1, -1, 1, 1])
        result = linear_model.fit(rows)
        self.assertEqual(result["status"], "estimate_only")
        self.assertIsNone(result["ci95_per_10_hpa"])

    def test_positive_variance_at_ratio_one_keeps_the_interval(self):
        rows = daily_rows([[0, 0, 2, 2], [2, 2, 0, 0]], [-1, -1, 1, 1])
        result = linear_model.fit(rows)
        self.assertEqual((result["ratio_per_10_hpa"], result["status"]), (1.0, "estimated"))
        self.assertGreater(result["variance"], 0)
        lo, hi = result["ci95_per_10_hpa"]
        self.assertLess(lo, 1.0)
        self.assertGreater(hi, 1.0)

    def test_fewer_than_two_clusters_returns_explicit_uncertainty_status(self):
        rows = daily_rows([[1, 2, 1, 2]], [-1, -1, 1, 1])
        model = linear_model.fit(rows)
        self.assertEqual((model["status"], model["uncertainty_issue"], model["ci95_per_10_hpa"]),
                         ("estimate_only", "insufficient_clusters", None))

    def test_zero_spline_variance_only_keeps_the_fixed_reference_interval(self):
        rows = daily_rows([[1] * 4, [1] * 4], [-6, 0, 3, 6])
        model = daily.analyze(rows)["spline"]
        self.assertEqual(model["status"], "estimate_only")
        self.assertIsNone(model["nonlinear_test"]["p"])
        self.assertTrue(any(p["fall_hpa"] == 0 for p in model["curve"]))
        for p in model["curve"]:
            self.assertEqual(p["ratio"], 1)
            self.assertEqual(p["ci"], [1, 1] if p["fall_hpa"] == 0 else None)


class WindowAuditTests(unittest.TestCase):
    def test_balanced_margins_cannot_hide_a_first_only_day(self):
        impossible = dict(clock(8180, 8000), fall=17.0)
        any_only = clock(8000, 8180, 8000)
        for series in ("station", "sea_level"):
            with self.subTest(series=series):
                rows = [hourly_row("2035-01-01", None), hourly_row("2035-01-08", None)]
                for row, window in zip(rows, [impossible, any_only]):
                    row["series"][series]["96"] = window
                payload = {"origin": "artificial", "rows": rows}
                with self.assertRaisesRegex(ValueError, "first_fall <= fall"):
                    validate("hourly", payload)
                with patch.object(hourly, "fit", side_effect=AssertionError("Invalid input reached a fit")):
                    with self.assertRaisesRegex(ValueError, "first_fall <= fall"):
                        hourly.analyze(rows)
                    with self.assertRaisesRegex(ValueError, "first_fall <= fall"):
                        analyze("hourly", payload)

    def test_inconsistent_magnitudes_rejected_even_with_equal_flags(self):
        for first, any_start, span in [(5, 4, 6), (22, 21, 25), (-1, 2, 2), (0, -1, 2), (5, 6, 5)]:
            with self.subTest(first=first, any_start=any_start, span=span):
                window = dict(clock(8000), first_fall=first, fall=any_start, range=span)
                with self.assertRaisesRegex(ValueError, "first_fall <= fall"):
                    hourly.analyze([hourly_row("2035-01-01", window)])

    def test_partial_missing_or_nonfinite_window_is_rejected_before_masking(self):
        for field, value in (("fall", None), ("first_fall", None), ("fall_3h", None), ("first_fall", True),
                             ("range", float("inf")), ("fall", float("nan"))):
            with self.subTest(field=field, value=value):
                window = dict(clock(8000), **{field: value})
                with self.assertRaisesRegex(ValueError, "finite measurements"):
                    hourly.analyze([hourly_row("2035-01-01", window, prior_days=3)])
        row = hourly_row("2035-01-01", clock(8000))
        del row["series"]["station"]["96"]["first_fall"]
        with self.assertRaisesRegex(ValueError, "complete or null"):
            hourly.analyze([row])
        del row["series"]["station"]["96"]
        with self.assertRaisesRegex(ValueError, "explicit 96-hour"):
            hourly.analyze([row])

    def test_duplicate_site_day_or_json_window_key_is_rejected(self):
        a = hourly_row("2035-01-01", None)
        b = hourly_row("2035-01-01", clock(8000, 8180, 8000))
        with self.assertRaisesRegex(ValueError, "Repeated site and date"):
            validate("hourly", {"origin": "artificial", "rows": [a, b]})
        with self.assertRaisesRegex(ValueError, "Repeated site and date"):
            hourly.analyze([a, b])
        with self.assertRaisesRegex(ValueError, "Duplicate JSON field"):
            read_json(StringIO('{"96":null,"96":null}'))

    def test_shared_denominator_equality_and_any_only_days(self):
        both = clock(8180, 8000)
        only_any = clock(8000, 8180, 8000)
        below = clock(8179, 8000)
        rows = [hourly_row("2035-01-01", both, count=5),
                hourly_row("2035-01-08", only_any, sea_level=both, count=3),
                hourly_row("2035-01-15", below, count=2),
                hourly_row("2035-01-22", None, sea_level=only_any, count=9),
                hourly_row("2035-01-29", both, sea_level=both, prior_days=3, count=8)]
        result = hourly.analyze(rows)
        station = result["station"]["threshold96"]
        self.assertEqual(station, dict(complete_days=3, first_days=1, any_days=2, additional_days=1,
                                       first_informative_admissions=10, any_informative_admissions=10))
        models = result["station"]["models"]
        self.assertEqual(models["first_fall_96_ge18"]["sample"], models["fall_96_ge18"]["sample"])
        self.assertEqual(models["fall_96_ge18"]["exposed"]["admissions"], 8)
        sea = result["sea_level"]["threshold96"]
        self.assertEqual((sea["complete_days"], sea["first_days"], sea["any_days"], sea["additional_days"]),
                         (2, 1, 2, 1))

    def test_all_windows_missing_produce_zero_support(self):
        summary = hourly.analyze([hourly_row("2035-01-01", None)])["station"]["threshold96"]
        self.assertEqual(list(summary.values()), [0] * 6)

    def test_display_rejects_contradictory_aggregate_before_writing(self):
        def input_result():
            rows = [hourly_row("2035-01-01", clock(8180, 8000), sea_level=clock(8000))]
            return {"analysis": "hourly", "origin": "artificial", "results": hourly.analyze(rows)}

        for error in ("additional", "denominator", "informative", "partition"):
            with self.subTest(error=error):
                doc = input_result()
                group = doc["results"]["sea_level" if error == "denominator" else "station"]
                if error == "additional":
                    group["threshold96"]["additional_days"] += 1
                elif error == "denominator":
                    group["models"]["first_fall_96_ge18"]["sample"]["days"] += 1
                elif error == "informative":
                    group["threshold96"]["first_informative_admissions"] = -1
                else:
                    group["models"]["fall_96_ge18"]["unexposed"]["days"] += 1
                with patch.object(display.Path, "mkdir", side_effect=AssertionError("Created a partial display")):
                    with self.assertRaises(ValueError):
                        display.render(doc, "artificial-unused-output")


if __name__ == "__main__":
    unittest.main()
