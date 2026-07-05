# Portfolio Optimization

A Python project for analyzing and modeling a multi-asset portfolio built from **TSLA** (Tesla, high-growth/high-volatility equity), **BND** (Vanguard Total Bond Market ETF, low-volatility fixed income), and **SPY** (S&P 500 ETF, diversified equity benchmark). The project pulls historical market data, runs exploratory time-series analysis on each asset, and lays the groundwork for forecasting and portfolio-optimization work on top of that data.

## Repository Structure

```
portfolio-optimization/
├── .github/workflows/     # GitHub Actions CI configuration
├── data/processed/        # Cleaned/processed data output (e.g. financial_data.csv)
├── notebooks/             # Jupyter notebooks for analysis
├── src/                   # Reusable Python source code (e.g. data extraction & EDA logic)
├── requirements.txt       # Project dependencies
└── .gitignore
```

## What's Implemented

The core building block is a data extraction/EDA class (imported in the notebooks as `from src.scrap import ExtractFinancialData`) that, for a given ticker, pulls historical OHLCV data via `yfinance` and runs a standard exploratory pipeline:

- **Data extraction** — downloads historical Date/Open/High/Low/Close/Volume data for the ticker.
- **Data quality checks** — missing-value scan and dtype validation.
- **Descriptive statistics** — summary stats plus skewness/kurtosis for price and volume columns.
- **Visualizations** — price/volume plots for each ticker.
- **Stationarity testing** — Augmented Dickey-Fuller (ADF) test on the closing price series.
- **Risk metrics** — historical Value at Risk (VaR) and annualized Sharpe Ratio.
- **Persistence** — appends the processed series to `data/processed/financial_data.csv` for downstream use.

This pipeline is run independently for TSLA, BND, and SPY in the notebooks, producing a shared processed dataset that can feed into further modeling.

## Tech Stack

Based on `requirements.txt`:

| Library | Role |
|---|---|
| `yfinance` | Historical market data retrieval |
| `pandas` | Data wrangling and time-series handling |
| `matplotlib`, `seaborn`, `plotly` | Static and interactive visualization |
| `scipy`, `statsmodels` | Statistical tests (e.g. ADF stationarity test) and distribution stats |
| `pmdarima` | Auto-ARIMA time-series forecasting |
| `scikit-learn` | Machine learning utilities |
| `tensorflow` | Deep learning models (e.g. LSTM-based forecasting) |
| `PyPortfolioOpt` | Portfolio construction/optimization (e.g. efficient frontier, Sharpe-maximizing weights) |

The presence of `pmdarima`, `tensorflow`, and `PyPortfolioOpt` alongside the EDA code indicates the project is structured to grow from exploratory analysis into time-series forecasting and, ultimately, portfolio weight optimization across the three assets — the EDA notebooks are the first stage of that pipeline.

## Getting Started

### Prerequisites
- Python 3.x

### Installation

```bash
git clone https://github.com/soliana-k/portfolio-optimization.git
cd portfolio-optimization
pip install -r requirements.txt
```

### Usage

Open a notebook in `notebooks/` and run the EDA pipeline for a given ticker:

```python
from src.scrap import ExtractFinancialData

tsla_eda = ExtractFinancialData("TSLA")
tsla_eda.run()
```

Repeat with `"BND"` and `"SPY"` to build out the full processed dataset in `data/processed/`.

