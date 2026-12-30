<div dir="rtl" style="text-align: right;">

# راهنمای موقت ساخت GitHub Pages برای احسان

> **یادداشت:** این فایل موقتی است و پس از راه‌اندازی GitHub Pages می‌توانید آن را پاک کنید (`docs/GITHUB_PAGES_GUIDE_FOR_EHSAN.md`).

---

## پیشنهاد ساختار صفحه GitHub Pages

مخزن در حال حاضر شامل فایل‌های آماده برای تبدیل به یک صفحه علمی زیبا و تعاملی است:

1. **نوت‌بوک HTML آماده:** فایل `notebooks/JointRF_AAV_Analysis.html` یک نسخه کاملاً مستقل (با نمودارهای Base64 و فرمول‌های MathJax) است که می‌توانید مستقیم به‌عنوان یکی از صفحات یا در تب `Analysis Notebook` لینک بدهید.
2. **بنر و فلوچارت:**
   - `assets/header.jpg` — بنر اصلی پروژه (`JointRF-AAV`)
   - `assets/architecture_flowchart.jpg` — دیاگرام معماری مدل و خط لوله داده (`300 DPI`)
3. **نمودارهای کلیدی مقاله:** در مسیر `paper/figures/` موجود هستند:
   - `eda_correlations_and_distributions.png` (تحلیل اکتشافی و `VIF`)
   - `significant_biomarkers_inference.png` (نتایج استنباط آماری `OLS` و `Ordinal Probit`)
   - `learning_curves_train_val_test.png` (مقایسه `Train / Val / Test`)
   - `confusion_matrices_comparison.png` (ماتریس‌های درهم‌ریختگی آزمون نهایی)
4. **نسخه PDF مقاله:** `paper/manuscript_en.pdf` (برای دکمه `Download Paper PDF`).

---

## بخش‌های پیشنهادی برای صفحه وب
- **Hero Section:** بنر `JointRF-AAV` + دکمه‌های `Read Paper (PDF)`، `Open Interactive Notebook` و `View Source Code`.
- **Method & Constraint Overview:** نمایش `assets/architecture_flowchart.jpg` و توضیح مختصر شرط شناساپذیری $\sigma_b^2 + \sigma_e^2 = 1$ و تابع زیان `Joint NLL`.
- **Interactive Results Table:** جدول مقایسه `Regular RF` در برابر `Joint RF` روی `Case 1 (22 features)` و `Case 2 (16 features)` (اعداد دقیق در `results/benchmark_results.json` و `results/multi_split_comparison.csv`).
- **Key Figures Gallery:** نمایش نمودارهای `paper/figures/`.
- **Authors & Supervision:** علیرضا جهانبخش، احسان شهبازی، و استاد راهنما/نویسنده مسئول: دکتر احسان بهرامی سامانی (دانشگاه شهید بهشتی).

---

## نکته مهم درباره Public کردن و GitHub Pages
- در پلن رایگان گیت‌هاب، **GitHub Pages** فقط روی مخازن **Public** فعال است (مگر حساب Pro/Education فعال باشد).
- **پیش از Public کردن مخزن:** حتماً درباره نگهداری یا حذف فایل خام `data/260216 V3_2026 von 250228_DataFreeze.csv` طبق شرایط مجوز مقاله مرجع (`Jerke et al., 2026`) تصمیم بگیرید.

## مراحل فعال‌سازی
1. فایل‌های سایت (مثلاً `index.html` و پوشه‌های استاتیک) را داخل پوشه `docs/` یا برنچ `gh-pages` قرار دهید.
2. از مسیر `Settings → Pages`، گزینه **Source** را روی `Deploy from a branch` و پوشه `/docs` (یا `gh-pages`) تنظیم کنید.
3. لینک نهایی صفحه: `https://alizjahan.github.io/Joint-Random-Forest-AAV-Vasculitis-Paper/`
4. پس از اتمام، این فایل (`docs/GITHUB_PAGES_GUIDE_FOR_EHSAN.md`) را حذف کنید.

</div>
