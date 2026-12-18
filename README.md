# ML Load Balancer

این پروژه زمان پردازش درخواست‌ها را روی دو سرور پیش‌بینی می‌کند و پنج سیاست توزیع بار را مقایسه می‌کند. پوشهٔ `data` چهار CSV شبیه‌سازی‌شده برای آموزش و ارزیابی دارد. زمان‌های واقعی آزمون پس از تخصیص خوانده می‌شوند.

## اجرا در PowerShell

مخزن را clone کنید و PowerShell را در پوشهٔ پروژه، کنار `load_balancer.py`، باز کنید. Python 3.10 یا جدیدتر لازم است.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe load_balancer.py
.\.venv\Scripts\python.exe -m unittest -v
```

برای اجرای کد با مسیر داده و خروجی دلخواه:

```powershell
.\.venv\Scripts\python.exe load_balancer.py --data-dir .\data --output-dir .\results
```

در محیط تهیهٔ گزارش از Python 3.12.2، NumPy 2.5.5، pandas 3.1.2، scikit-learn 1.10.0، Matplotlib 3.11.2 و XGBoost 3.0.4 استفاده شد. بذر هر مدل تصادفی ۴۲ است.

## پیش‌بینی زمان پردازش با XGBoost

مدل چهارم در تابع `build_models` با `XGBRegressor` ساخته می‌شود. تابع هدف خطای مربعی است و مدل با ۱۶۰ مرحله، عمق حداکثر ۳ و نرخ یادگیری ۰٫۰۷ آموزش می‌بیند. تابع `greedy_schedule` با همان قاعدهٔ زودترین پایان، روش پنجم یعنی `XGBoost + LB` را می‌سازد. پس از نهایی شدن هر پنج برنامه، فایل پاسخ آزمون برای محاسبهٔ خطاها و بازپخش خوانده می‌شود.

## فایل‌های خروجی

| فایل | محتوا |
|---|---|
| `results/metrics.csv` | مقایسهٔ چهار مدل و پنج سیاست با MAE، RMSE، Makespan و میانگین انتظار |
| `results/predictions.csv` | ۳۸۴ ردیف شامل پیش‌بینی و زمان واقعی ۹۶ زوج برای هر یک از چهار مدل |
| `results/schedules.csv` | ۲۴۰ تخصیص شامل ۴۸ درخواست هر سیاست و زمان‌های شروع، پایان و انتظار |
| `results/prediction_errors.png` | نمودار MAE و RMSE روی تمام زوج‌های آزمون |
| `results/makespan.png` و `results/average_waiting.png` | نمودارهای عملکرد سامانه |
| `results/report.html` | گزارش فارسی بر پایهٔ خروجی همان اجرا |
| `load-balancing-report.pdf` و `workflow.png` | گزارش نتایج و دیاگرام کل جریان پروژه |

گزارش HTML را کنار سه نمودار پوشهٔ `results` نگه دارید. برای ساخت دوبارهٔ PDF، گزارش HTML را در مرورگر باز کنید، در تنظیمات چاپ A4 و گزینهٔ Save as PDF را انتخاب کنید و Headers and footers را خاموش کنید.

در آزمون دستی، تخصیص زمان‌های ۳، ۴ و ۲ ثانیه به A، B و A باید انتظارهای ۰، ۰ و ۳ ثانیه، زمان اتمام ۵ ثانیه و میانگین انتظار ۱ ثانیه را تولید کند. در اجرای داده‌های بسته، زمان اتمام Round Robin برابر ۲۰۴٫۹۰۴ ثانیه است. این زمان با XGBoost به ۱۹۱٫۹۱۹ ثانیه و با Random Forest به ۱۹۰٫۰۶۳ ثانیه می‌رسد.
