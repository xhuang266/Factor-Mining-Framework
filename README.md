# Factor Mining Framework and Evaluation

## Overview
This project implements a complete quantitative research pipeline for mining, combining, and evaluating alpha factors. It covers the entire lifecycle from data simulation and feature engineering to machine learning optimization (Elastic Net) and rigorous performance testing (Quantile Backtesting, IC Analysis, and Factor Decay).

## Project Structure

* **`src/step0_factors.py`**: 
  - Generates mock market data (OHLCV, PE, Order Book, Sentiment).
  - Implements logic fission (parameter sweeping) and WorldQuant-style operators.
  - Calculates classic financial factors (Momentum, Value), microstructure factors, and behavioral factors.
* **`src/step1_model.py`**:
  - Performs Z-Score standardization.
  - Uses **Elastic Net** (Regularized Linear Regression) to optimize factor weights.
* **`src/step2_backtest.py`**:
  - Performs a **Quantile Backtest** on a simulated 100-stock universe.
  - Groups stocks into quintiles daily to check for monotonic performance (Monotonicity).
* **`src/step3_ic.py`**:
  - Calculates **Rank IC** (Information Coefficient) and **ICIR** (Information Ratio).
  - Visualizes the distribution of daily IC.
* **`src/step4_decay.py`**:
  - Analyzes signal decay by calculating Lagged IC over a 10-day horizon to determine the signal's half-life.

## Key Metrics & Methods

* **Parameter Sweeping**: Testing multiple windows (5d, 10d, 60d) for return factors.
* **Cross-Sectional Ranking**: Comparing assets against peers rather than their own history.
* **Elastic Net**: Combining Lasso and Ridge regression to handle multicollinearity and select features.
* **Monotonicity**: Ensuring that the top-ranked portfolio consistently outperforms the bottom-ranked portfolio.
* **Rank IC**: Spearman correlation between the signal rank and future return rank.

## How to Run

1. Install dependencies:
   ```bash
   pip install -r requirements.txt