# StudentSignals AI — Student Performance Analytics (PS2)

Interactive Python & Streamlit platform for analyzing student marks and attendance, computing descriptive statistics (mean & variance), quantifying attendance-performance correlation, identifying linear assessment trends, flagging at-risk students early, and generating AI-powered summaries via the **Gemini API** (`google-genai` Interactions API).

## Quick Start

```bash
# 1. Create and activate virtual environment (already created in .venv if set up)
python -m venv .venv
.venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Generate the synthetic dataset (optional, pre-generated in data/)
python data/generate_dataset.py

# 4. Set your Gemini API key (or paste it inside the Streamlit sidebar)
copy .env.example .env
# Edit .env and set GEMINI_API_KEY=...

# 5. Launch the dashboard
streamlit run app.py
```

## Key Features

- **Synthetic CSV Dataset + Custom CSV Upload:** 60 students × 5 subjects × 5 assessments (`1,500` records) in `data/student_performance.csv`, plus automatic normalization for custom tidy or wide CSVs.
- **Statistical Engine (`analytics.py`):** Mean, sample & population variance, standard deviation, Pearson $r$, Spearman $\rho$, OLS linear trend slopes ($\beta_1, R^2, p$-value), $z$-scores, and multi-factor risk scoring.
- **Interactive Visualizations (`app.py`):** Plotly box plots, heatmaps, scatter + OLS regression, trajectory charts, plus Matplotlib subject mean/SD & variance figures.
- **Gemini API Intelligence (`gemini_advisor.py`):**
  - Structured Cohort Executive Briefing (`response_format` JSON Schema with `gemini-4-hydrogen`).
  - Individual Student Performance Summary, 2-Week Intervention Plan & Advisor Outreach Draft.
  - Streaming Multi-Turn Faculty Copilot (`stream=True`, `previous_interaction_id`).
- **Documentation & Math Formulation:** See [docs/PROJECT_DOCUMENTATION.md](docs/PROJECT_DOCUMENTATION.md).
