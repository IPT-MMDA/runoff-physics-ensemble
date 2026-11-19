"""Monthly scarcity, gap fallback, and isolation of target observations."""
from dataclasses import replace
from datetime import date, timedelta
import unittest

import torch

from complexity_ensemble.kan_case_study import CaseStudyConfig, prepare_data, run_case_study
from complexity_ensemble.kan_masking import monthly_week_dates
from complexity_ensemble.kan_coverage import coverage_inventory, planned_usage
from complexity_ensemble.regional import BasinCatalogRecord, CAMELSCHCatalog
from test_kan_case_study import small_config, synthetic_series


class MonthlyMaskTests(unittest.TestCase):
    def test_calendar_weeks_partial_missing_months_and_years(self):
        dates = [date(2000, 1, d) for d in (1, 3, 8, 15, 29)]
        dates += [date(2001, 1, d) for d in (9, 14, 15, 29)]
        dates += [date(2000, 2, 29), date(2000, 4, 30)]
        self.assertEqual(monthly_week_dates(reversed(dates)), {
            date(2000, 1, 1), date(2000, 1, 3), date(2001, 1, 9),
            date(2001, 1, 14), date(2000, 2, 29), date(2000, 4, 30)})
        self.assertEqual(monthly_week_dates([]), set())

    def test_full_calendar_keeps_at_most_seven_days_in_every_month(self):
        dates = [date(2000, 1, 1) + timedelta(days=i) for i in range(366)]
        kept = monthly_week_dates(dates)
        self.assertEqual(len(kept), 84)
        self.assertTrue(all(d.day <= 7 for d in kept))

    def config(self):
        return replace(small_config(), observation_policy="monthly_week", validation_basins=(),
                       selected_models=("mlp_source_target", "mlp_target_target", "mlp_mixed_target"))

    def test_loader_coverage_and_readiness_agree_without_budget_requirements(self):
        config = replace(self.config(), observation_budgets=(9999,))
        series = synthetic_series()
        data = prepare_data(config, series_by_basin=series)
        # Training starts on Jan 9: the first eligible block is Jan 8–14.
        self.assertEqual(int(data["target"].train.sum()), 6)
        self.assertEqual(int(data["source"].train.sum()), 22)
        self.assertEqual(int(data["target"].test.sum()), 15)
        self.assertEqual(len(data["target"].forcing), 56)
        catalog = CAMELSCHCatalog(".", [BasinCatalogRecord(b) for b in series])
        report = coverage_inventory(config, catalog, series_by_basin=series)
        row = next(r for r in report["items"] if r["basin_id"] == "target")
        self.assertEqual(row["training_observations"], 22)
        self.assertEqual(row["masked_training_observations"], 6)
        usage = planned_usage(row, "target", [9999], 3, config.selected_models)
        self.assertEqual(usage["train_used"], 6)
        self.assertEqual(usage["readiness"], "Ready")
        self.assertTrue(row["target_budget_ready"])

    def test_hidden_labels_and_other_targets_cannot_change_local_fits(self):
        config = replace(self.config(), target_basins=("target", "other"))
        series = synthetic_series()
        series["other"] = replace(series["target"], basin_id="other")
        before = run_case_study(config, series_by_basin=series)
        q = series["target"].discharge.clone()
        q[14:30] = q[14:30] * 100 + 200  # Hidden training observations.
        series["target"] = replace(series["target"], discharge=q)
        series["other"] = replace(series["other"], discharge=series["other"].discharge * 20 + 50)
        after = run_case_study(config, series_by_basin=series)
        fits = lambda result: [f for f in result["model_fits"] if f.get("target_basin") == "target" or f["training_scope"] == "source"]
        self.assertEqual(fits(before), fits(after))
        predictions = lambda result: [r for r in result["predictions"] if r["basin_id"] == "target"]
        self.assertEqual(predictions(before), predictions(after))
        self.assertEqual(len(before["model_fits"]), 5)
        for fit in before["model_fits"]:
            if fit["training_scope"] != "source":
                self.assertEqual(set(fit["training_labels"]) & {"target", "other"}, {fit["target_basin"]})
        self.assertEqual(before["audit"]["target_training_dates"]["target"],
                         [date(2001, 1, d).isoformat() for d in range(9, 15)])

    def test_insufficient_remaining_labels_and_invalid_policy_are_rejected(self):
        series = synthetic_series()
        q = series["target"].discharge.clone()
        q[8:30] = float("nan")
        q[8] = 1.
        series["target"] = replace(series["target"], discharge=q)
        with self.assertRaisesRegex(ValueError, "after monthly masking"):
            prepare_data(self.config(), series_by_basin=series)
        with self.assertRaisesRegex(ValueError, "Observation policy"):
            replace(self.config(), observation_policy="bad").validate()
        self.assertEqual(CaseStudyConfig().observation_policy, "monthly_week")
