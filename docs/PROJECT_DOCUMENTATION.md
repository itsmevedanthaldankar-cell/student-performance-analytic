# PS2 — AI-Powered Student Performance Analytics (StudentSignals AI)

## 1. Project Overview

**StudentSignals AI** is an interactive Python and Streamlit analytics platform designed to help educators and academic advisors analyze student marks and attendance, quantify statistical dispersion and correlations, detect declining academic trajectories early, and generate actionable **Gemini API** intervention reports.

---

## 2. System Architecture

| Layer | Module / File | Responsibility |
|---|---|---|
| Synthetic Data Generator | `data/generate_dataset.py` | Generates reproducible student-subject-assessment records (`data/student_performance.csv`). |
| Statistical Engine | `analytics.py` | Computes descriptive statistics, Pearson/Spearman correlation, OLS linear trends, $z$-scores, and composite risk tiers using NumPy, Pandas, and SciPy. |
| Gemini AI Advisor | `gemini_advisor.py` | Calls the `google-genai` Interactions API (`gemini-4-hydrogen`) for structured JSON cohort briefings, structured individual intervention plans, and streaming multi-turn copilot Q&A. |
| Interactive Dashboard | `app.py` | Streamlit UI combining Plotly interactive visualizations, Matplotlib statistical variance plots, threshold controls, CSV upload/export, and AI workflows. |
| Automated Tests | `tests/test_analytics.py` | Unit tests verifying descriptive math, correlation, linear regression, CSV normalization, and risk tiering. |

---

## 3. Mathematical Formulation

### 3.1 Mean and Variance

Given $n$ score observations $x_1, x_2, \dots, x_n$:

$$\bar{x} = \frac{1}{n} \sum_{i=1}^{n} x_i$$

Sample variance ($s^2$, Bessel-corrected with $n-1$ degrees of freedom) and population variance ($\sigma^2$):

$$s^2 = \frac{1}{n - 1} \sum_{i=1}^{n} (x_i - \bar{x})^2, \qquad \sigma^2 = \frac{1}{n} \sum_{i=1}^{n} (x_i - \bar{x})^2$$

Standard deviation is $s = \sqrt{s^2}$, measuring typical spread around the mean in original mark units.

### 3.2 Attendance–Performance Correlation

Let $a_i$ denote student $i$'s mean attendance percentage and $m_i$ denote student $i$'s mean marks across $N$ students.

1. **Pearson Product-Moment Correlation ($r$)** measures linear association:

$$r = \frac{\sum_{i=1}^{N} (a_i - \bar{a})(m_i - \bar{m})}{\sqrt{\sum_{i=1}^{N} (a_i - \bar{a})^2 \sum_{i=1}^{N} (m_i - \bar{m})^2}}, \qquad r \in [-1, 1]$$

Statistical significance is evaluated via the $t$-statistic with $df = N - 2$:

$$t = r \sqrt{\frac{N - 2}{1 - r^2}}$$

2. **Spearman Rank Correlation ($\rho$)** measures monotonic association on ranked values $\text{rg}(a_i), \text{rg}(m_i)$, making it robust to outliers.

### 3.3 Simple Linear Trends (Ordinary Least Squares)

For a sequence of $T$ assessments $t \in \{1, 2, \dots, T\}$ with observed marks $y_t$:

$$\hat{y}_t = \beta_0 + \beta_1 t$$

where the trend slope $\beta_1$ and intercept $\beta_0$ minimize $\sum_{t=1}^{T}(y_t - \hat{y}_t)^2$:

$$\beta_1 = \frac{\sum_{t=1}^{T}(t - \bar{t})(y_t - \bar{y})}{\sum_{t=1}^{T}(t - \bar{t})^2}, \qquad \beta_0 = \bar{y} - \beta_1 \bar{t}$$

The coefficient of determination is:

$$R^2 = 1 - \frac{\sum_{t=1}^{T}(y_t - \hat{y}_t)^2}{\sum_{t=1}^{T}(y_t - \bar{y})^2}$$

- $\beta_1 \ge +\tau_{\text{slope}}$: **Improving**
- $-\tau_{\text{slope}} < \beta_1 < +\tau_{\text{slope}}$: **Stable**
- $\beta_1 \le -\tau_{\text{slope}}$: **Declining** (early-warning signal)

### 3.4 Cohort $z$-Score and At-Risk Indicator Model

Each student's overall average $\bar{m}_i$ is standardized relative to cohort mean $\mu_{\text{cohort}}$ and standard deviation $\sigma_{\text{cohort}}$:

$$z_i = \frac{\bar{m}_i - \mu_{\text{cohort}}}{\sigma_{\text{cohort}}}$$

The composite risk score $R_i \in [0, 100]$ aggregates five interpretable risk signals:
1. **Attendance deficit:** $a_i < \theta_{\text{att}}$ (default $75\%$)
2. **Overall performance deficit:** $\bar{m}_i < \theta_{\text{marks}}$ (default $50$)
3. **Negative trajectory:** $\beta_{1,i} \le \tau_{\text{slope}}$ (default $-1.5$ marks/assessment)
4. **Subject failure count:** number of subjects with mean $< \theta_{\text{pass}}$ (default $40$)
5. **Cohort negative outlier:** $z_i \le -1.25$

Students are categorized into **High Risk** ($R_i \ge 45$ or $\ge 2$ risk triggers), **Moderate Risk** ($15 \le R_i < 45$ or $1$ trigger), or **On Track**.

---

## 4. Gemini API Integration

`gemini_advisor.py` uses the official **`google-genai` (>= 3.5.0) Interactions API** (`client.interactions.create`) with `gemini-4-hydrogen` (selectable with `gemini-4-argon`, `gemini-4-neon`, or `gemini-3.5-flash-lite`):

1. **Structured Cohort Executive Briefing:** Uses `response_format={"type": "text", "mime_type": "application/json", "schema": COHORT_SUMMARY_SCHEMA}` to guarantee valid JSON fields (`executive_headline`, `overall_assessment`, `attendance_impact_insight`, `subject_bottlenecks`, `recommended_faculty_actions`, `early_warning_priority_notes`).
2. **Structured Individual Student Intervention Report:** Uses `response_format` with `STUDENT_REPORT_SCHEMA` to generate targeted strengths, risk drivers, a 2-week intervention checklist, and an advisor outreach email draft.
3. **Streaming Multi-Turn Faculty Copilot:** Uses `stream=True` and `previous_interaction_id` so instructors can ask follow-up questions in real time while Gemini retains the cohort context across turns.
