"""Write the audit CSV files, comparison charts, and Persian report."""

from html import escape
from pathlib import Path
from string import Template

import matplotlib

# نمودارها مستقیم در فایل ذخیره می‌شوند و برای اجرا نیازی به باز شدن پنجرهٔ گرافیکی نیست.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


COLORS = ("#60738c", "#b66823", "#2675a6", "#13786c", "#7753a0")
KEYS = ["Request_ID", "Server"]
ACTUAL = "Actual_Processing_Time"


# رسم نمودار | طول هر میله مقدار معیار را نشان می‌دهد. عدد بهترین روش پررنگ می‌شود.
def chart_bars(axis, labels, values, colors, title, precision, best):
    bars = axis.barh(labels, values, color=colors, height=0.58)
    limit = max(values) * 1.27 or 1.0
    axis.set(title=title, xlim=(0, limit), xlabel="Seconds")
    axis.invert_yaxis()
    axis.xaxis.grid(True, color="#e0e7ed")
    axis.set_axisbelow(True)
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.spines["bottom"].set_color("#becdd8")
    axis.tick_params(axis="both", length=0, colors="#233a50")
    for label, bar, value in zip(labels, bars, values):
        axis.text(value + limit * 0.019, bar.get_y() + bar.get_height() / 2,
                  f"{value:.{precision}f}", va="center", color="#16324b",
                  fontweight="bold" if label == best else "normal")


# نمودار خطا چهار مدل دارد. دو نمودار عملکرد هر پنج روش، از جمله روش نوبتی، را مقایسه می‌کنند.
def write_charts(output_dir, summary):
    comparison = summary.set_index("Method")
    prediction = comparison.dropna(subset=["MAE"])
    labels = prediction.index.str.replace(" + LB", "", regex=False)
    fig, axes = plt.subplots(1, 2, layout="constrained", figsize=(10.8, 2.85))
    for metric, axis in zip(("MAE", "RMSE"), axes):
        # در هر چهار معیار، مقدار کوچک‌تر بهتر است. کمینهٔ هر معیار را جداگانه پیدا می‌کنیم.
        best = prediction[metric].idxmin().removesuffix(" + LB")
        chart_bars(axis, labels, prediction[metric], COLORS[1:], metric, 3, best)
    fig.savefig(output_dir / "prediction_errors.png", dpi=180, facecolor="white")
    plt.close(fig)

    metrics = [
        ("Makespan", "Makespan", "makespan.png"),
        ("Average_Waiting_Time", "Average waiting time", "average_waiting.png"),
    ]
    for field, title, filename in metrics:
        fig, axis = plt.subplots(layout="constrained", figsize=(10.8, 2.65))
        chart_bars(axis, comparison.index, comparison[field], COLORS, title, 2,
                   comparison[field].idxmin())
        fig.savefig(output_dir / filename, dpi=180, facecolor="white")
        plt.close(fig)


# آماده‌سازی گزارش | ردیف‌های محاسبه‌شده را به جدول HTML تبدیل می‌کنیم.
def table_rows(records):
    return "\n".join(
        "<tr>" + "".join(f"<td>{value}</td>" for value in record) + "</tr>"
        for record in records
    )


def english(value):
    return f'<bdi dir="ltr">{escape(value)}</bdi>'


def metric_value(value):
    return "—" if pd.isna(value) else english(f"{value:.3f}")


# مقایسه با روش پایه | از همین اعداد برای جدول‌های گزارش و پاسخ به پرسش‌های تحلیلی استفاده می‌شود.
def write_report(output_dir, summary, predictions, timelines, observed_pairs, servers, seed):
    comparison = summary.set_index("Method")
    baseline = comparison.loc["Round Robin"]
    method_rows = table_rows(
        (english(method), *(metric_value(value) for value in row))
        for method, row in comparison.iterrows()
    )
    # تعداد کارهای هر سرور و آخرین زمان پایان آن، تعادل بار واقعی دو صف را نشان می‌دهند.
    load_rows = table_rows(
        (english(method), *(english(f'{counts.get(s, 0)} / {loads.get(s, 0):.3f}')
                            for s in ("A", "B")))
        for method, timeline in timelines.items()
        for counts, loads in [(timeline.groupby("Server").size(),
                               timeline.groupby("Server")["Finish_Time"].max())]
    )
    gains = []
    for method, row in comparison.iloc[1:].iterrows():
        # اختلاف مثبت به معنی کاهش زمان نسبت به روش نوبتی است و اختلاف منفی افزایش زمان را نشان می‌دهد.
        delta_m = baseline["Makespan"] - row["Makespan"]
        delta_w = baseline["Average_Waiting_Time"] - row["Average_Waiting_Time"]
        makespan_direction = "کمتر" if delta_m > 0 else "بیشتر" if delta_m < 0 else "برابر"
        waiting_direction = "کمتر" if delta_w > 0 else "بیشتر" if delta_w < 0 else "برابر"
        gains.append(f"<li>در روش {english(method)}، زمان اتمام {metric_value(abs(delta_m))} ثانیه "
                     f"{makespan_direction} و میانگین انتظار {metric_value(abs(delta_w))} ثانیه "
                     f"{waiting_direction} بود.</li>")

    prediction = comparison.dropna(subset=["MAE"])
    # برای توضیح اثر نوع درخواست، میانگین CPU و ورودی‌وخروجی را روی هر سرور جداگانه می‌گیریم.
    workload = observed_pairs.groupby(["Request_Type", "Server"])[ACTUAL].mean()
    error_rows = {}
    for model in ("Decision Tree", "Random Forest", "XGBoost"):
        model_errors = predictions.loc[predictions["Model"] == model]
        error_rows[model] = (model_errors[ACTUAL] - model_errors["Predicted_Time"]).abs().max()
    # آیا مدلی که کمترین RMSE را دارد، زمان اتمام کل کارها را هم کمینه کرده است؟
    same_best = prediction["RMSE"].idxmin() == comparison["Makespan"].idxmin()
    relation = ("در این اجرا انتخاب بر اساس RMSE و Makespan یکسان بود."
                if same_best else "در این اجرا رتبهٔ اول RMSE با رتبهٔ اول Makespan متفاوت بود.")
    speeds = servers.set_index("Server")["Server_Speed"]
    template = Template((Path(__file__).with_name("report_template.html")).read_text(encoding="utf-8"))
    rendered = template.substitute(
        methods=method_rows, loads=load_rows, gains="".join(gains), seed=seed,
        speed_a=english(f'{speeds["A"]:.1f}'), speed_b=english(f'{speeds["B"]:.1f}'),
        cpu_a=metric_value(workload.get(("CPU-intensive", "A"))),
        cpu_b=metric_value(workload.get(("CPU-intensive", "B"))),
        io_a=metric_value(workload.get(("IO-intensive", "A"))),
        io_b=metric_value(workload.get(("IO-intensive", "B"))),
        lowest_mae=english(prediction["MAE"].idxmin().removesuffix(" + LB")),
        lowest_rmse=english(prediction["RMSE"].idxmin().removesuffix(" + LB")),
        best_makespan=english(comparison["Makespan"].idxmin()),
        best_waiting=english(comparison["Average_Waiting_Time"].idxmin()),
        mae=metric_value(prediction["MAE"].min()), rmse=metric_value(prediction["RMSE"].min()),
        forest_max=metric_value(error_rows["Random Forest"]),
        xgb_max=metric_value(error_rows["XGBoost"]),
        tree_max=metric_value(error_rows["Decision Tree"]),
        relation=relation,
    )
    (output_dir / "report.html").write_text(rendered, encoding="utf-8")


# خروجی نهایی | این تابع را run در load_balancer.py فراخوانی می‌کند. فایل metrics.csv یک سطر برای هر روش دارد.
def write_outputs(output_dir, summary, forecasts, timelines, actual, pairs, servers, seed):
    output_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output_dir / "metrics.csv", index=False, float_format="%.9f")
    predictions = []
    for model, forecast in forecasts.items():
        compared = forecast.merge(actual, on=KEYS, validate="one_to_one")
        predictions.append(compared.assign(Model=model))
    # جدول پیش‌بینی‌ها شامل ۴ مدل × ۹۶ زوج = ۳۸۴ ردیف است.
    detail = pd.concat(predictions, ignore_index=True)
    detail.to_csv(output_dir / "predictions.csv", index=False, float_format="%.9f")
    # جدول اجرا شامل ۵ روش × ۴۸ درخواست = ۲۴۰ ردیف است. هر ردیف یک تخصیص قطعی را نشان می‌دهد.
    schedules = pd.concat([frame.assign(Method=method) for method, frame in timelines.items()],
                          ignore_index=True)
    schedules.to_csv(output_dir / "schedules.csv", index=False, float_format="%.9f")
    write_charts(output_dir, summary)
    write_report(output_dir, summary, detail, timelines, pairs.merge(actual, on=KEYS), servers, seed)
