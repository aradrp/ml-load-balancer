"""Predict processing times, schedule test requests, and evaluate the schedules."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor


# مسیر مطالعه برای ارائه: از main به run بروید. در run ترتیب آموزش، تخصیص و ارزیابی مشخص است.
# بذر ۴۲ انتخاب‌های تصادفی درخت و جنگل را در اجرای مجدد با همین محیط تکرارپذیر می‌کند.
ROOT = Path(__file__).resolve().parent
SEED = 42
SERVERS = ("A", "B")
REQUEST_TYPES = {"CPU-intensive", "IO-intensive"}
REQUEST_ID = "Request_ID"
TARGET = "Processing_Time"
ACTUAL = "Actual_Processing_Time"
# برای هر درخواست دو زمان داریم. کلید اتصال، ترکیب شناسهٔ درخواست و نام سرور است.
# فقط چهار ستون FEATURES وارد مدل می‌شوند. زمان آموزش هدف مدل است و شناسه برای مرتب‌سازی است.
KEYS = [REQUEST_ID, "Server"]
NUMERIC = ["Request_Size", "Server_Speed"]
CATEGORICAL = ["Request_Type", "Server"]
FEATURES = ("Request_Size", "Request_Type", "Server", "Server_Speed")
TEST_IDS = [f"TEST-{index:03d}" for index in range(1, 49)]


# آماده‌سازی داده | کنترل تعداد ردیف‌ها، خانه‌های خالی، تکراری بودن کلید و دامنهٔ مقادیر عددی.
def read_table(path, columns, row_count, key, numeric=(), nonnegative=()):
    frame = pd.read_csv(path, encoding="utf-8-sig", usecols=columns)
    if len(frame) != row_count or frame.isna().any().any():
        raise ValueError(f"{path.name}: expected {row_count} complete rows.")
    if frame.duplicated(key).any():
        raise ValueError(f"{path.name}: duplicate key {key}.")
    for column in numeric:
        frame[column] = pd.to_numeric(frame[column], errors="raise")
        below_minimum = frame[column] < 0 if column in nonnegative else frame[column] <= 0
        if not np.isfinite(frame[column]).all() or below_minimum.any():
            raise ValueError(f"{path.name}: invalid values in {column}.")
    return frame


# ورودی پیش از تصمیم | این تابع فقط دادهٔ آموزش، درخواست‌های آزمون و مشخصات سرورها را می‌خواند.
def read_inputs(data_dir):
    training = read_table(data_dir / "training_data.csv", [REQUEST_ID, *FEATURES, TARGET],
                          480, KEYS, [*NUMERIC, TARGET], nonnegative=["Request_Size"])
    requests = read_table(data_dir / "test_requests.csv",
                          [REQUEST_ID, "Request_Size", "Request_Type"], 48, REQUEST_ID,
                          ["Request_Size"], nonnegative=["Request_Size"])
    servers = read_table(data_dir / "server_specs.csv", ["Server", "Server_Speed"],
                         2, "Server", ["Server_Speed"])
    # هر شناسهٔ آموزشی باید دو بار با اندازه و نوع یکسان ظاهر شود، یک بار روی هر سرور.
    groups = training.groupby(REQUEST_ID)
    if (set(training["Server"]) != set(SERVERS) or not groups.size().eq(2).all()
            or not groups[["Request_Size", "Request_Type"]].nunique().eq(1).all().all()):
        raise ValueError("training_data.csv: expected 240 consistent requests paired with A and B.")
    if set(servers["Server"]) != set(SERVERS):
        raise ValueError("server_specs.csv: expected exactly servers A and B.")
    if sorted(requests[REQUEST_ID]) != TEST_IDS or set(training[REQUEST_ID]) & set(TEST_IDS):
        raise ValueError("Expected TEST-001 through TEST-048, disjoint from training IDs.")
    if not (set(training["Request_Type"]) | set(requests["Request_Type"])) <= REQUEST_TYPES:
        raise ValueError("Request_Type must be CPU-intensive or IO-intensive.")
    return training, requests.sort_values(REQUEST_ID), servers


# مرز ارزیابی | این تابع در run پس از تعیین هر پنج برنامه فراخوانی می‌شود.
# مقایسهٔ کلیدها تضمین می‌کند برای هر ۹۶ زوج آزمون دقیقاً یک پاسخ داریم.
def read_actual_times(path, pairs):
    actual = read_table(path, [*KEYS, TARGET], len(pairs), KEYS, [TARGET])
    if set(actual[KEYS].itertuples(index=False, name=None)) != set(
            pairs[KEYS].itertuples(index=False, name=None)):
        raise ValueError(f"{path.name}: expected exact test request–server pairs.")
    return actual.rename(columns={TARGET: ACTUAL})


# جلوگیری از نشت داده | اندازه و نوع درخواست، نام سرور و توان نسبی پردازنده را برمی‌داریم.
def feature_frame(frame):
    return frame.loc[:, list(FEATURES)]


# ضرب دکارتی | ۴۸ درخواست × ۲ سرور = ۹۶ ورودی برای هر مدل. هنوز سروری انتخاب نشده است.
def build_test_pairs(requests, servers):
    return requests.merge(servers, how="cross").sort_values(KEYS, ignore_index=True)


# بخش اول تمرین | سه رگرسور اصلی و مدل XGBoost در run با fit آموزش می‌بینند.
def build_models():
    estimators = {
        # ریج | خطای مربعی به‌علاوهٔ جریمهٔ L2 روی ضرایب را کمینه می‌کند. شدت جریمه برابر ۱ است.
        "Ridge": Ridge(alpha=1.0),
        # درخت تصمیم | با تقسیم داده بر اساس ویژگی‌ها، برگ‌هایی با حداقل ۳ نمونه می‌سازد.
        # پیش‌بینی هر برگ، میانگین زمان نمونه‌های آموزشی همان برگ است.
        "Decision Tree": DecisionTreeRegressor(min_samples_leaf=3, random_state=SEED),
        # جنگل تصادفی | از آموزش ۲۰۰ درخت روی نمونه‌های بازنمونه‌گیری‌شده استفاده می‌کند.
        # خروجی میانگین پیش‌بینی درخت‌هاست. هر برگ دست‌کم ۲ نمونه دارد.
        "Random Forest": RandomForestRegressor(n_estimators=200, min_samples_leaf=2,
                                               random_state=SEED, n_jobs=1),
        # XGBoost | در هر مرحله یک درخت کم‌عمق برای اصلاح خطای پیش‌بینی فعلی آموزش می‌بیند.
        # نرخ یادگیری سهم هر درخت را در پیش‌بینی تجمعی تعیین می‌کند. هدف، کاهش خطای مربعی است.
        "XGBoost": XGBRegressor(
            objective="reg:squarederror", n_estimators=160, max_depth=3,
            learning_rate=0.07, tree_method="hist", random_state=SEED, n_jobs=1,
        ),
    }
    return {
        # هر مدل زنجیرهٔ پیش‌پردازش خودش را دارد و تبدیل‌ها را فقط از دادهٔ آموزش یاد می‌گیرد.
        name: make_pipeline(
            ColumnTransformer([
                # استانداردسازی ویژگی‌های عددی برای ریج، اثر تفاوت مقیاس‌ها بر جریمهٔ ضرایب را کم می‌کند.
                ("numeric", StandardScaler() if name == "Ridge" else "passthrough", NUMERIC),
                # برای نوع درخواست و نام سرور ستون‌های صفر و یک می‌سازیم تا ترتیب مصنوعی وارد مدل نشود.
                ("categories", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                 CATEGORICAL),
            ]),
            estimator,
        )
        for name, estimator in estimators.items()
    }


# قاعدهٔ تمرین | فقط زمان‌های صفر و منفی به ۰٫۰۱ ثانیه تبدیل می‌شوند.
def positive_predictions(values):
    if not np.isfinite(values).all():
        raise ValueError("A model produced a non-finite prediction.")
    return np.where(values <= 0, 0.01, values)


# بخش دوم تمرین | روش پایهٔ نوبتی از زمان پیش‌بینی‌شده استفاده نمی‌کند.
# بعد از مرتب‌سازی، باقیماندهٔ تقسیم اندیس بر ۲ به‌ترتیب ۰ و ۱ است، یعنی A سپس B.
def round_robin(request_ids):
    rows = [(request_id, SERVERS[index % len(SERVERS)])
            for index, request_id in enumerate(sorted(request_ids))]
    return pd.DataFrame(rows, columns=KEYS)


# بخش دوم تمرین | هر چهار مدل از همین سیاست حریصانه برای انتخاب زودترین پایان استفاده می‌کنند.
# برای هر مدل، بار تخمینی دو صف را مستقل از مدل قبلی از صفر شروع می‌کنیم.
def greedy_schedule(predictions):
    loads = dict.fromkeys(SERVERS, 0.0)
    assignments = []
    for request_id, time_a, time_b in predictions.sort_index()[list(SERVERS)].itertuples():
        # پایان تخمینی = مجموع زمان کارهای قبلی صف + مدت پیش‌بینی‌شدهٔ درخواست جاری روی همان سرور.
        finish_a = loads["A"] + time_a
        finish_b = loads["B"] + time_b
        # علامت مساوی تضمین می‌کند در تساوی، سرور A انتخاب شود.
        if finish_a <= finish_b:
            server, duration, finish = "A", time_a, finish_a
        else:
            server, duration, finish = "B", time_b, finish_b
        # فقط بار سرور منتخب جلو می‌رود. دو زمان پیشنهادی را برای بررسی تصمیم در خروجی نگه می‌داریم.
        loads[server] = finish
        assignments.append((request_id, server, duration, finish_a, finish_b))
    return pd.DataFrame(assignments, columns=[
        *KEYS, "Predicted_Time", "Estimated_Finish_A", "Estimated_Finish_B",
    ])


# دقت مدل | خطا را برای هر ۹۶ زوج، حتی گزینه‌های انتخاب‌نشده، محاسبه می‌کنیم.
# اتصال بر اساس کلید دو ستونی باعث می‌شود ترتیب سطرهای فایل پاسخ اثری نداشته باشد.
def evaluate_predictions(predicted, actual_times):
    joined = predicted.merge(actual_times, on=KEYS, how="left", validate="one_to_one")
    actual, forecast = joined[ACTUAL], joined["Predicted_Time"]
    # MAE میانگین قدرمطلق خطاست. RMSE جذر میانگین مربع خطاست و به خطاهای بزرگ حساس‌تر است.
    return float(mean_absolute_error(actual, forecast)), float(mean_squared_error(
        actual, forecast,
    ) ** 0.5)


# بخش سوم تمرین | تخصیص‌ها ثابت‌اند. برای هر روش دو صف تازه با زمان‌های واقعی شبیه‌سازی می‌کنیم.
def replay(assignments, actual_times):
    timeline = assignments.merge(actual_times, on=KEYS, how="left", validate="one_to_one")
    if timeline[ACTUAL].isna().any():
        raise ValueError("A scheduled request–server pair has no actual time.")
    loads = dict.fromkeys(SERVERS, 0.0)
    starts, finishes = [], []
    for server, duration in timeline[["Server", ACTUAL]].itertuples(index=False, name=None):
        # هر سرور هم‌زمان یک کار می‌گیرد. شروع کار جاری برابر پایان کار قبلی همان سرور است.
        start = loads[server]
        finish = start + duration
        starts.append(start)
        finishes.append(finish)
        loads[server] = finish
    timeline["Start_Time"] = starts
    timeline["Finish_Time"] = finishes
    # انتظار = شروع منهای ورود. چون همه در زمان صفر وارد شده‌اند، انتظار با شروع برابر است.
    timeline["Waiting_Time"] = starts
    # زمان اتمام کل سیستم، بزرگ‌ترین پایان است. میانگین انتظار را روی هر ۴۸ درخواست می‌گیریم.
    return timeline, max(finishes), float(timeline["Waiting_Time"].mean())


# نقشهٔ اجرای پروژه | ترتیب الگوریتم‌ها
def run(data_dir, output_dir):
    from presentation import write_outputs

    training, requests, servers = read_inputs(data_dir)
    pairs = build_test_pairs(requests, servers)
    forecasts = {}
    # ابتدا خط مبنا را می‌سازیم. سپس با هر یک از چهار مدل یک برنامهٔ مستقل تولید می‌کنیم.
    schedules = {"Round Robin": round_robin(requests[REQUEST_ID])}
    for name, model in build_models().items():
        # آموزش روی ۴۸۰ زوج | چهار ویژگی ورودی و یک زمان پردازش به‌عنوان پاسخ آموزشی.
        model.fit(feature_frame(training), training[TARGET])
        forecast = pairs[KEYS].copy()
        # پیش‌بینی روی ۹۶ زوج | برای هر درخواست دو زمان داریم که در مرحلهٔ بعد مقایسه می‌شوند.
        forecast["Predicted_Time"] = positive_predictions(model.predict(feature_frame(pairs)))
        forecasts[name] = forecast
        # pivot دو سطر هر درخواست را به یک سطر با دو ستون A و B تبدیل می‌کند و به زمان‌بند می‌دهد.
        schedules[f"{name} + LB"] = greedy_schedule(
            forecast.pivot(index=REQUEST_ID, columns="Server", values="Predicted_Time"),
        )

    # هر پنج برنامهٔ تخصیص قبل از خواندن فایل پاسخ تکمیل شده‌اند.
    # از این خط به بعد، زمان‌های واقعی آزمون برای سنجش خطا و بازپخش در دسترس‌اند.
    actual_times = read_actual_times(data_dir / "test_actual_times.csv", pairs)
    errors = {f"{name} + LB": evaluate_predictions(forecast, actual_times)
              for name, forecast in forecasts.items()}
    metrics, timelines = [], {}
    for method, assignments in schedules.items():
        timeline, makespan, mean_wait = replay(assignments, actual_times)
        # روش نوبتی زمان را پیش‌بینی نمی‌کند. دو خانهٔ خطای آن در جدول خالی می‌مانند.
        mae, rmse = errors.get(method, (None, None))
        metrics.append((method, mae, rmse, makespan, mean_wait))
        timelines[method] = timeline

    summary = pd.DataFrame(metrics, columns=[
        "Method", "MAE", "RMSE", "Makespan", "Average_Waiting_Time",
    ])
    # خروجی‌ها | در presentation.py جدول‌ها، نمودارها و گزارش HTML از نتایج محاسبه‌شده ساخته می‌شوند.
    write_outputs(output_dir, summary, forecasts, timelines, actual_times, pairs, servers, SEED)
    return summary


# نقطهٔ شروع اجرا | مسیرهای پیش‌فرض data و results از کنار همین فایل خوانده می‌شوند.
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data",
                        help="Directory holding the four assignment CSV files.")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results",
                        help="Directory for CSVs, plots, and the HTML report.")
    args = parser.parse_args()
    try:
        summary = run(args.data_dir, args.output_dir)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")
    print(summary.to_string(index=False, na_rep="-", float_format=lambda x: f"{x:.3f}"))
    print(f"Outputs: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
