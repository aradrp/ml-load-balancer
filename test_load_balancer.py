import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from load_balancer import (
    FEATURES, build_test_pairs, evaluate_predictions, feature_frame,
    greedy_schedule, positive_predictions, replay, round_robin, run,
)


class HomeworkTests(unittest.TestCase):
    # آزمون نشت داده | ورود شناسه یا زمان واقعی به ویژگی‌های مدل باید این آزمون را ناموفق کند.
    def test_features_use_only_the_four_permitted_columns(self):
        source = pd.DataFrame([{
            "Request_ID": "TEST-001", "Processing_Time": 99, "Request_Size": 8,
            "Request_Type": "CPU-intensive", "Server": "A", "Server_Speed": 2,
        }])
        features = feature_frame(source)
        self.assertEqual(list(features.columns), list(FEATURES))
        self.assertTrue({"Request_ID", "Processing_Time"}.isdisjoint(features.columns))

    # دو ردیف آزمون باید با توان واقعی همان سرور ساخته شوند، حتی اگر ترتیب سرورها جابه‌جا باشد.
    def test_both_servers_use_their_own_speed(self):
        requests = pd.DataFrame([{
            "Request_ID": "TEST-001", "Request_Size": 12, "Request_Type": "IO-intensive",
        }])
        servers = pd.DataFrame({"Server": ["B", "A"], "Server_Speed": [1.0, 2.0]})
        pairs = build_test_pairs(requests, servers)
        self.assertEqual(pairs[["Server", "Server_Speed"]].values.tolist(),
                         [["A", 2.0], ["B", 1.0]])

    # مقدار مثبت ۰٫۰۰۵ باید حفظ شود. فقط پیش‌بینی صفر یا منفی اصلاح می‌شود.
    def test_only_nonpositive_predictions_are_replaced(self):
        actual = positive_predictions(np.array([-3.0, 0.0, 0.005, 2.0]))
        np.testing.assert_array_equal(actual, [0.01, 0.01, 0.005, 2.0])

    # روش نوبتی باید ابتدا شناسه‌ها را مرتب کند و تخصیص را از سرور A آغاز کند.
    def test_round_robin_orders_ids_and_starts_at_a(self):
        result = round_robin(["TEST-003", "TEST-002", "TEST-001"])
        self.assertEqual(result["Request_ID"].tolist(), ["TEST-001", "TEST-002", "TEST-003"])
        self.assertEqual(result["Server"].tolist(), ["A", "B", "A"])

    # تساوی در گام‌های اول و سوم به نفع A است. هر بار فقط یک صف جلو می‌رود.
    def test_greedy_ties_go_to_a_and_load_changes_only_for_selected_server(self):
        predictions = pd.DataFrame({"A": [2.0, 2.0, 2.0], "B": [2.0, 2.0, 2.0]},
                                   index=["TEST-002", "TEST-003", "TEST-001"])
        result = greedy_schedule(predictions)
        self.assertEqual(result["Server"].tolist(), ["A", "B", "A"])
        self.assertEqual(result["Estimated_Finish_A"].tolist(), [2.0, 4.0, 4.0])
        self.assertEqual(result["Estimated_Finish_B"].tolist(), [2.0, 2.0, 4.0])

    # مثال دستی تمرین | زمان‌های ۳، ۴ و ۲ روی A، B و A به انتظارهای ۰، ۰ و ۳ می‌رسند.
    def test_replay_matches_the_hand_calculated_example(self):
        assignments = round_robin(["TEST-001", "TEST-002", "TEST-003"])
        times = pd.DataFrame({
            "Request_ID": ["TEST-002", "TEST-003", "TEST-001"],
            "Server": ["B", "A", "A"], "Actual_Processing_Time": [4.0, 2.0, 3.0],
        })
        timeline, makespan, average = replay(assignments, times)
        self.assertEqual(timeline["Waiting_Time"].tolist(), [0.0, 0.0, 3.0])
        self.assertEqual(timeline["Finish_Time"].tolist(), [3.0, 4.0, 5.0])
        self.assertEqual((makespan, average), (5.0, 1.0))

    # ترتیب پاسخ‌ها برعکس است. خطاهای مطلق ۱ و ۳، میانگین ۲ و RMSE برابر با جذر ۵ را می‌دهند.
    def test_prediction_error_uses_both_servers_and_matches_pair_keys(self):
        predicted = pd.DataFrame({
            "Request_ID": ["TEST-001", "TEST-001"], "Server": ["A", "B"],
            "Predicted_Time": [3.0, 6.0],
        })
        actual = pd.DataFrame({
            "Request_ID": ["TEST-001", "TEST-001"], "Server": ["B", "A"],
            "Actual_Processing_Time": [9.0, 2.0],
        })
        mae, rmse = evaluate_predictions(predicted, actual)
        self.assertEqual(mae, 2.0)
        self.assertAlmostEqual(rmse, 5**0.5)


    # آزمون یکپارچه | هر دو پیش‌بینی XGBoost باید به زمان‌بند برسند و هر ۴۸ تصمیم قابل بازسازی باشند.
    def test_xgboost_forecasts_and_scheduling(self):
        with TemporaryDirectory() as folder:
            output = Path(folder)
            summary = run(Path(__file__).parent / "data", output)
            predictions = pd.read_csv(output / "predictions.csv")
            schedules = pd.read_csv(output / "schedules.csv")
            report = (output / "report.html").read_text(encoding="utf-8")

        self.assertIn("XGBoost + LB", summary["Method"].tolist())
        self.assertIn("XGBoost + LB", report)
        rows = predictions[predictions["Model"] == "XGBoost"]
        pairs = rows.pivot(index="Request_ID", columns="Server", values="Predicted_Time")
        self.assertEqual(pairs.shape, (48, 2))
        self.assertTrue((pairs > 0).all().all())
        chosen = schedules[schedules["Method"] == "XGBoost + LB"]
        self.assertEqual(chosen["Request_ID"].tolist(), pairs.index.tolist())
        loads = {"A": 0.0, "B": 0.0}
        for row in chosen.itertuples():
            times = pairs.loc[row.Request_ID]
            best = min(("A", "B"), key=lambda s: loads[s] + times[s])
            self.assertEqual(row.Server, best)
            loads[best] += times[best]


if __name__ == "__main__":
    unittest.main()
