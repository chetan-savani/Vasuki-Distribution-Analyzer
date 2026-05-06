
<div align="center">


# 🐍 VASUKI Distribution Analyzer

**An AI-Powered Advanced Distribution Analysis Sub-Module of ResearchShesha**

[![Python](https://img.shields.io/badge/Python-96.9%25-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.28.0-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![OpenAI](https://img.shields.io/badge/OpenAI-GPT--4o--mini-412991?style=for-the-badge&logo=openai&logoColor=white)](https://openai.com/)
[![License](https://img.shields.io/badge/License-Academic%20Use-green?style=for-the-badge)](https://github.com/chetan-savani/Vasuki-Distribution-Analyzer)
[![Part of ResearchShesha](https://img.shields.io/badge/Part%20of-ResearchShesha-blueviolet?style=for-the-badge)](https://github.com/chetan-savani/ResearchShesha)

> *"Named after the mythological serpent symbolizing depth and wisdom — VASUKI automatically identifies the best-fitting statistical distribution from any dataset."*

---

**Advanced Distribution Analyzer &nbsp;|&nbsp; 📊 15 Distributions &nbsp;|&nbsp; 🔄 Batch Mode Available**

</div>

---

<div align="center">

🐍 [About VASUKI](#-about-vasuki) · 🔗 [ResearchShesha](#-connection-to-researchshesha) · 🖥️ [Dashboard](#-dashboard-preview) · ✨ [Features](#-key-features) · 📚 [Distributions](#-distribution-library) · 📐 [Methodology](#-statistical-methodology) · 🛠️ [Tech Stack](#-technology-stack) · 📁 [Structure](#-project-structure) · ⚙️ [Setup](#-installation--setup) · 📖 [Usage](#-usage-guide) · ⚡ [Benchmarks](#-performance-benchmarks) · 📋 [Sample Report](#-sample-output-report) · 🌍 [SDG](#-sdg-alignment) · 🎓 [Academic](#-academic-context) · 📖 [Citation](#-citation) · 🤝 [Contributing](#-contributing)

</div>

---

## 🐍 About VASUKI

**VASUKI** is a specialized, AI-powered distribution analysis sub-module embedded within the **ResearchShesha** ecosystem.

VASUKI automatically identifies the **best-fitting statistical distribution** from any numerical dataset column across **15 discrete and continuous distribution families**, with AI-generated plain-language explanations powered by **OpenAI GPT-4o-mini**.

The name *"Vasuki"* is inspired by the mythological serpent — a symbol of **depth, precision, and wisdom** — representing the tool's mission to deeply analyze data and extract the most meaningful mathematical model from any given dataset.

### 🎯 What Problem Does VASUKI Solve?

Traditional distribution identification requires:
- Expert-level manual testing of dozens of probability models
- Specialized statistical software (R, SAS, MATLAB) with steep learning curves
- Hours of analysis for a single column
- Technical expertise to interpret goodness-of-fit results

**VASUKI eliminates all of these barriers** by automating the entire pipeline — from data preprocessing to distribution ranking to plain-language explanation — in **under 2 seconds per column**.

---

## 🔗 Connection to ResearchShesha

VASUKI is an **integrated sub-module** of [**ResearchShesha**](https://github.com/chetan-savani/ResearchShesha) — the parent AI-powered statistical analysis and data cleaning platform.

```
ResearchShesha (Main Platform)
├── 📊 Data View Tab
├── 🧹 Data Cleaning Tab
├── 🔬 Hypothesis Testing Tab
├── 📈 Regression Analysis Tab
├── 📝 Report Generation Tab
└── 🐍 VASUKI Sub-Module  ← (This Repository)
    ├── Single Column Analysis
    ├── Batch Mode (Multi-Column)
    ├── AI Explanations (GPT-4o-mini)
    └── Word & Excel Report Generation
```

While ResearchShesha handles the full statistical workflow, **VASUKI specializes exclusively in distribution identification** — a task that would otherwise require expert-level knowledge and manual effort.

| Feature | ResearchShesha | VASUKI |
|---------|---------------|--------|
| Data Cleaning | ✅ | — |
| Hypothesis Testing | ✅ | — |
| Regression Analysis | ✅ | — |
| Distribution Fitting | ✅ (via VASUKI) | ✅ Core Feature |
| Batch Distribution Analysis | — | ✅ |
| AI Explanations | ✅ | ✅ |
| Word/Excel Reports | ✅ | ✅ |

---

## 🖥️ Dashboard Preview



<img width="1600" height="810" alt="Vasuki Dashboard" src="https://github.com/user-attachments/assets/bd3d1321-cf9e-49d9-960d-3a783f2c4a2e" />


**Dashboard Highlights:**
- 📚 **Distribution Library** — Sidebar showing all 7 discrete + 8 continuous distributions
- 📤 **Upload Panel** — Drag & drop CSV or Excel (up to 200MB)
- 💡 **AI Tip** — Reminder to add OpenAI API key for AI explanations
- 📄 **Word Reports: Enabled** — Auto-report generation status
- 📁 **Save Path** — Configurable output folder for generated reports

---

## ✨ Key Features

### 🔍 Automatic Distribution Identification
- Tests **15 probability distributions** simultaneously (7 discrete + 8 continuous)
- Auto-detects whether data is discrete or continuous using integer-value analysis
- Applies IQR-based outlier removal before fitting for cleaner results
- Returns ranked results with fit scores normalized to **[0, 1]**

### 🤖 AI-Powered Explanations (GPT-4o-mini)
- Two-level prompt system: master role + distribution-specific contextual prompts
- Generates plain-language interpretations of statistical findings
- **Offline fallback** — works without an API key using rule-based explanations
- API cost: ~$0.001 per analysis (1,000 analyses ≈ $1.00 total)

### 🔄 Batch Mode — Multi-Column Analysis
- Analyze all numeric columns simultaneously with real-time progress tracking
- Aggregated comparison metrics: unique distributions, average fit scores, best/worst columns
- **5 Plotly chart types** for cross-column visual comparison
- Batch of 10 columns × 5,000 rows completed in **under 20 seconds**

### 📄 Professional Report Generation
- Auto-numbered Microsoft Word `.docx` reports (`report1.docx`, `report2.docx`, …)
- Dated Excel `.xlsx` batch reports for multi-column summaries
- Reports include: fitted parameters, top 5 distributions, fit scores, data statistics, and AI explanations
- Faculty-reviewed format meeting academic presentation standards

### 📊 Composite Goodness-of-Fit Scoring
VASUKI uses a **weighted composite score** — not just a single test — making it significantly more reliable than any individual test:

$$S_{comp} = \frac{w_{KS} \cdot S_{KS} + w_{AD} \cdot S_{AD} + w_{\chi^2} \cdot S_{\chi^2} + w_{LL} \cdot S_{LL}}{w_{KS} + w_{AD} + w_{\chi^2} + w_{LL}}$$

---

## 📚 Distribution Library

VASUKI supports **15 probability distributions** across two categories:

### 🎲 Discrete Distributions (7)

| Distribution | Key Parameters | Best For |
|---|---|---|
| **Bernoulli** | p | Binary outcomes (success/failure) |
| **Binomial** | n, p | Fixed number of trials |
| **Poisson** | λ | Count of rare events (call centers, defects) |
| **Geometric** | p | Trials until first success |
| **Negative Binomial** | n, p | Trials until k-th success |
| **Hypergeometric** | N, K, n | Sampling without replacement |
| **Discrete Uniform** | a, b | Equal probability over integers |

### 📈 Continuous Distributions (8)

| Distribution | Key Parameters | Best For |
|---|---|---|
| **Normal (Gaussian)** | μ, σ | Heights, test scores, measurement errors |
| **Uniform** | a, b | Equal probability over an interval |
| **Exponential** | λ | Time between events, survival analysis |
| **Gamma** | shape, scale | Waiting times, insurance claims |
| **Beta** | α, β | Proportions, probabilities |
| **Log-Normal** | μ, σ | Income, stock prices, BMI |
| **Weibull** | shape, scale | Reliability, failure time analysis |
| **Logistic** | μ, s | Growth curves, logistic regression base |

---

## 📐 Statistical Methodology

VASUKI uses a **four-test composite scoring system** to identify the best-fitting distribution:

### 1. 🧪 Kolmogorov-Smirnov (KS) Test
Measures the maximum absolute difference between the empirical CDF and the theoretical CDF:

$$D_n = \sup_x |F_n(x) - F(x)|$$

Score transformed to [0,1] via: `Score = exp(-2 × Dₙ × √n)`

### 2. 📏 Anderson-Darling (AD) Test
Provides greater sensitivity in the **tails** of distributions — particularly useful for distinguishing Log-Normal from Gamma in skewed data.

### 3. 📊 Chi-Square Goodness-of-Fit
Used primarily for **discrete distributions**, comparing observed vs. expected frequencies:

$$\chi^2 = \sum_{i=1}^{k} \frac{(O_i - E_i)^2}{E_i}$$

### 4. 📉 Normalized Log-Likelihood Score
Average per-observation log-likelihood mapped to [0,1] via the sigmoid function:

$$Score = \frac{1}{1 + e^{-\bar{L}}}, \quad \bar{L} = \frac{\ell(\hat{\theta}; x)}{n}$$

### 🏆 Final Composite Score
All applicable scores are weighted and averaged. Bonus adjustments are applied for distributions whose structural properties match data characteristics (e.g., Poisson receives a bonus when **mean ≈ variance**).

---

## 🛠️ Technology Stack

| Library | Version | Purpose |
|---|---|---|
| **Streamlit** | 1.28.0 | Web UI framework — no HTML/JS required |
| **Pandas** | 2.1.3 | Data manipulation and file I/O (CSV, Excel) |
| **NumPy** | 1.26.2 | Numerical computing and array operations |
| **SciPy** | 1.11.4 | Statistical distributions, goodness-of-fit testing |
| **Plotly** | 5.18.0 | Interactive data visualizations |
| **python-docx** | 1.1.0 | Automated Word report generation |
| **OpenAI** | ≥1.6.1 | GPT-4o-mini AI explanations (optional) |
| **openpyxl** | latest | Excel batch report generation |

---

## 📁 Project Structure

```
Vasuki-Distribution-Analyzer/
│
├── app.py                      # Entry point: UI, single/batch mode routing
├── distribution_analyzer.py    # Core engine: preprocessing, fitting, composite scoring
├── ai_explainer.py             # GPT-4o-mini integration; 2-level prompt system
├── batch_analyzer.py           # Multi-column analysis; comparison metrics
├── comparison_visualizer.py    # Plotly comparison charts (5 chart types)
├── report_generator.py         # Auto-numbered Word .docx and Excel reports
├── excel_exporter.py           # Excel export utilities
├── config.py                   # Configuration and path management
├── requirements.txt            # Python dependencies
├── .gitignore                  # Git ignore rules
│
├── system_prompts/             # AI prompt files
│   ├── master_prompt.txt       # Master AI role definition
│   ├── discrete/               # Distribution-specific prompts (Poisson, Binomial, etc.)
│   └── continuous/             # Distribution-specific prompts (Normal, Gamma, etc.)
│
├── Documents/                  # Documentation and project report
├── For checking tool data sets/ # Sample datasets for testing
└── Generated report/           # Output folder for auto-generated reports
```

---

## ⚙️ Installation & Setup

### Prerequisites
- Python 3.8 or higher
- pip package manager
- (Optional) OpenAI API key for AI-powered explanations

### Step 1 — Clone the Repository

```bash
git clone https://github.com/chetan-savani/Vasuki-Distribution-Analyzer.git
cd Vasuki-Distribution-Analyzer
```

### Step 2 — Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 3 — Configure OpenAI API Key (Optional)

Create a `.env` file in the root directory:

```env
OPENAI_API_KEY=your_openai_api_key_here
```

> 💡 **Tip:** Without an API key, VASUKI uses its built-in offline fallback explanations — all core distribution analysis features still work fully.

### Step 4 — Configure Report Output Path

In `config.py`, update the output path to your preferred local folder:

```python
REPORT_OUTPUT_PATH = "D:/vasuki_analyzer/Generated report/"
# Change to your preferred path, e.g.:
# REPORT_OUTPUT_PATH = "C:/Users/YourName/Documents/VasukiReports/"
```

### Step 5 — Run the Application

```bash
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`

---

## 📖 Usage Guide

### 🔍 Single Column Analysis

1. **Upload** your CSV or Excel file (up to 200MB)
2. **Select** the column you want to analyze from the dropdown
3. VASUKI automatically detects if the data is **discrete or continuous**
4. View the **ranked distribution results** with composite fit scores
5. Read the **AI-generated explanation** (requires OpenAI API key or uses offline fallback)
6. **Download** the auto-generated Word report

### 🔄 Batch Mode — Multiple Columns

1. Upload your dataset
2. Select **multiple columns** for simultaneous analysis
3. Watch real-time progress as VASUKI fits 15 distributions per column
4. Explore **5 comparison chart types** across all columns:
   - Distribution frequency bar chart
   - Fit score comparison
   - Mean vs. Std Dev scatter
   - Distribution type heatmap
   - Column ranking chart
5. Download the **batch Word report** (`.docx`) and **Excel summary** (`.xlsx`)

### 📊 Understanding the Results

| Fit Score Range | Quality | Interpretation |
|---|---|---|
| **0.80 – 1.00** | 🟢 Excellent | Distribution fits the data very well |
| **0.60 – 0.79** | 🟡 Good | Reliable mathematical model |
| **0.40 – 0.59** | 🟠 Moderate | Acceptable fit, review recommended |
| **0.00 – 0.39** | 🔴 Low | Poor fit, data may need cleaning |

---

## ⚡ Performance Benchmarks

| Operation | Response Time |
|---|---|
| CSV file load (1,000 rows, 20 cols) | < 0.5 seconds |
| Single column — 15 distributions (n = 1,000) | < 2 seconds |
| Batch mode — 10 columns × 5,000 rows | < 20 seconds |
| AI explanation (GPT-4o-mini) | 2–4 seconds |
| Word report generation | 3–5 seconds |
| Maximum tested dataset size | 100 MB+ CSV |

**Detection Accuracy (validated on 24 synthetic & real-world datasets):**
- Overall distribution detection accuracy: **≥ 90%**
- Discrete / Continuous classification accuracy: **~98%**
- All 6 Poisson variants correctly identified (call center, hospital, traffic, email, supermarket, defects)
- Log-Normal and Gamma correctly distinguished via Anderson-Darling tail sensitivity
- Report generation success rate: **100%** across all formats

---

## 📋 Sample Output Report

Below is a summary of what a VASUKI-generated report contains:

```
Batch Distribution Analysis Report
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Dataset: Medical Insurance Cost Dataset (insurance.csv)
Date: February 23, 2026

RESULTS SUMMARY:
┌───────────┬─────────────────┬────────┬───────────┐
│ Column    │ Distribution    │ Score  │ Mean      │
├───────────┼─────────────────┼────────┼───────────┤
│ age       │ Negative Binom. │ 0.0078 │ 39.21     │
│ bmi       │ Gamma           │ 0.4997 │ 30.66     │
│ children  │ Negative Binom. │ 0.0889 │ 1.09      │
│ charges   │ Log-Normal      │ 0.4152 │ 13270.42  │
└───────────┴─────────────────┴────────┴───────────┘

✅ Best Fitting Column: bmi (Gamma, Score: 0.4997)
📊 Unique Distributions Found: 3
📈 Average Fit Score: 0.2529 (25.3%)
```

> The full report includes: data statistics, fitted parameters, top 5 distributions per column, AI explanations, comparative visualizations, and recommendations.

---

## 🌍 SDG Alignment

This project contributes to the United Nations Sustainable Development Goals:

| SDG | Goal | How VASUKI Contributes |
|---|---|---|
| **SDG 4** | 🎓 Quality Education | Simplifies complex statistical concepts; supports students in data analysis without coding |
| **SDG 9** | 🏗️ Industry, Innovation & Infrastructure | Builds digital analytical infrastructure; promotes innovation in statistical computing |
| **SDG 17** | 🤝 Partnerships for the Goals | Enables knowledge sharing through standardized tools; supports reproducible research |

---

## 🎓 Academic Context

This project is developed as part of the **M.Sc. Applied Statistics** capstone project (2025–26) at **Veer Narmad South Gujarat University (VNSGU)**, Surat, Gujarat.

| Field | Details |
|---|---|
| **Institution** | Department of Statistics, Veer Narmad South Gujarat University, Surat |
| **Degree** | M.Sc. Applied Statistics (Semester IV) |
| **Academic Year** | 2025–26 |
| **Developer** | Savani Chetan Damajibhai |
| **Project Guide** | Ms. Disha B. Bharodiya — Department of Statistics, VNSGU |
| **HOD** | Dr. A. J. Rajyaguru — Professor & Head, Department of Statistics, VNSGU |

**Dataset Used for VASUKI Testing:**
- **Medical Insurance Cost Dataset** — Source: [Kaggle](https://www.kaggle.com/datasets/mirichoi0218/insurance)
- Best-fit distribution identified: **Log-Normal** (for insurance charges column)

---

## 📚 Key References

- Kolmogorov, A. N. (1933). *Sulla determinazione empirica di una legge di distribuzione.*
- Anderson, T. W., & Darling, D. A. (1952). *Asymptotic Theory of Certain Goodness of Fit Criteria.*
- Pearson, K. (1900). *On the criterion of a random sampling deviation.*
- SciPy Statistical Reference: https://docs.scipy.org/doc/scipy/reference/stats.html
- Streamlit Documentation: https://docs.streamlit.io
- NIST/SEMATECH e-Handbook of Statistical Methods: https://www.itl.nist.gov/div898/handbook/

---

## 🔗 Related Repository

| Repository | Description |
|---|---|
| 🔬 [**ResearchShesha**](https://github.com/chetan-savani/ResearchShesha) | Parent platform — Full statistical analysis, data cleaning, hypothesis testing, regression & report generation |
| 🐍 [**Vasuki-Distribution-Analyzer**](https://github.com/chetan-savani/Vasuki-Distribution-Analyzer) | This repository — Specialized distribution identification sub-module |

---

---

## 📖 Citation

If you use VASUKI in your research, please cite:

```bibtex
@software{vasuki2026,
  title  = {VASUKI Distribution Analyzer: AI-Powered Statistical Distribution Identification},
  author = {Savani Chetan Damajibhai},
  year   = {2026},
  url    = {https://github.com/chetan-savani/Vasuki-Distribution-Analyzer},
  note   = {Sub-module of ResearchShesha, M.Sc. Applied Statistics Capstone Project, VNSGU, Surat}
}
```

---

## 🤝 Contributing

This project was developed as an academic capstone submission. At this time, the codebase is not open for external contributions.

If you have suggestions, feedback, or questions, feel free to:

- Open an **Issue** on GitHub
- Reach out via the contact details in the Academic Context section

We appreciate your interest in VASUKI!

---

