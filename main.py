import warnings
from src.step0_factors import run_data_and_factors, plot_correlation
from src.step1_model import run_elastic_net
from src.step2_backtest import run_quantile_backtest
from src.step3_ic import run_ic_analysis
from src.step4_decay import run_decay_analysis

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

def main():
    print("=====================================================")
    print("   FACTOR MINING FRAMEWORK & EVALUATION PIPELINE     ")
    print("=====================================================")

    # Step 0: Data Generation and Factor Engineering
    # Generates mock data for 5 tickers and calculates multiple alpha factors
    print("\n>>> STEP 0: Generating Data & Engineering Factors...")
    df = run_data_and_factors()
    plot_correlation(df)

    # Step 1: Alpha Modeling with Elastic Net
    # Normalizes factors and uses Elastic Net to find optimal weights
    print("\n>>> STEP 1: Optimizing Factor Weights (Elastic Net)...")
    df_with_signal = run_elastic_net(df)

    # Step 2: Quantile Backtest (Monotonicity Check)
    # Simulates a larger universe (100 stocks) to test if higher signals lead to higher returns
    print("\n>>> STEP 2: Running Quantile Backtest (100 Stocks Simulation)...")
    df_backtest = run_quantile_backtest()

    # Step 3: Rank IC Analysis
    # Calculates Information Coefficient (IC) and Information Ratio (IR) to judge predictive power
    print("\n>>> STEP 3: Performing Rank IC Analysis...")
    run_ic_analysis(df_backtest)

    # Step 4: Factor Decay Analysis
    # Checks how long the signal remains predictive over 10 days
    print("\n>>> STEP 4: Analyzing Factor Decay (Lagged IC)...")
    run_decay_analysis()

    print("\n=====================================================")
    print("             PIPELINE COMPLETED SUCCESSFULLY         ")
    print("=====================================================")

if __name__ == "__main__":
    main()