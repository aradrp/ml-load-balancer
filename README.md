# ML Load Balancer

این پروژه زمان پردازش درخواست‌ها را روی دو سرور پیش‌بینی می‌کند و چهار سیاست توزیع بار را مقایسه می‌کند. پوشهٔ `data` چهار CSV شبیه‌سازی‌شده برای آموزش و ارزیابی دارد. زمان‌های واقعی آزمون پس از تخصیص خوانده می‌شوند.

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

در محیط تهیهٔ گزارش از Python 3.12.2، NumPy 1.26.4، pandas 2.2.1، scikit-learn 1.9.0 و Matplotlib 3.8.4 استفاده شد. بذر هر مدل تصادفی ۴۲ است.

## فایل‌های خروجی

| فایل | محتوا |
|---|---|
| `results/metrics.csv` | مقایسهٔ سه مدل و چهار سیاست با MAE، RMSE، Makespan و میانگین انتظار |
| `results/predictions.csv` | ۲۸۸ ردیف شامل پیش‌بینی و زمان واقعی ۹۶ زوج برای هر یک از سه مدل |
| `results/schedules.csv` | ۱۹۲ تخصیص شامل ۴۸ درخواست هر سیاست و زمان‌های شروع، پایان و انتظار |
| `results/prediction_errors.png` | نمودار MAE و RMSE روی تمام زوج‌های آزمون |
| `results/makespan.png` و `results/average_waiting.png` | نمودارهای عملکرد سامانه |
| `results/report.html` | گزارش فارسی بر پایهٔ خروجی همان اجرا |
| `load-balancing-report.pdf` و `workflow.png` | گزارش نتایج و دیاگرام کل جریان پروژه |

گزارش HTML را کنار سه نمودار پوشهٔ `results` نگه دارید. برای ساخت دوبارهٔ PDF، گزارش HTML را در مرورگر باز کنید، در تنظیمات چاپ A4 و گزینهٔ Save as PDF را انتخاب کنید و Headers and footers را خاموش کنید.

در آزمون دستی، تخصیص زمان‌های ۳، ۴ و ۲ ثانیه به A، B و A باید انتظارهای ۰، ۰ و ۳ ثانیه، زمان اتمام ۵ ثانیه و میانگین انتظار ۱ ثانیه را تولید کند. در اجرای داده‌های بسته، زمان اتمام Round Robin برابر ۲۰۴٫۹۰۴ و زمان اتمام Random Forest برابر ۱۹۰٫۰۶۳ ثانیه است.
