import os
from order import LimitOrderBook, Order
from simulator import MarketSimulator
from analysis import SlippageAnalyzer

def seed_book(lob):
    # Seed the book with some initial static depth to prevent early extreme volatility
    print("Seeding Limit Order Book with initial liquidity...")
    for i in range(1, 11):
        lob.add_limit_order(Order(f"seed_b{i}", "buy", 1500.0 - i, 100 * i))
        lob.add_limit_order(Order(f"seed_a{i}", "sell", 1500.0 + i, 100 * i))

def main():
    print("=== Market Microstructure Simulator ===")
    
    orders_csv = "Kaggle_HFT_Data.csv"
    trades_csv = "trades_output.csv"
    
    # Strictly require the dataset to exist
    if not os.path.exists(orders_csv):
        print(f"[ERROR] The dataset '{orders_csv}' is missing from the directory.")
        print("Please download your historical order flow data (e.g. from Kaggle) and place it in the folder.")
        print(f"Make sure to rename it to '{orders_csv}' before running the simulator.")
        import sys
        sys.exit(1)
    
    # 1. Initialize Order Book
    lob = LimitOrderBook(starting_price=1500.0)
    seed_book(lob)
    
    # 2. Run simulation from CSV
    MarketSimulator.run_from_csv(orders_csv, lob)
    
    # 3. Output Book State
    print("\nFinal Order Book State:")
    lob.displaybook(levels=5)
    
    # 4. Save trades to CSV
    trades_df = lob.get_trades_df()
    if not trades_df.empty:
        trades_df.to_csv(trades_csv, index=False)
        print(f"\nSaved {len(trades_df)} trade executions to '{trades_csv}'")
    
    # 5. Analyze execution
    analyzer = SlippageAnalyzer(lob)
    
    print("\n=== Execution Metrics ===")
    metrics = analyzer.get_metrics()
    for k, v in metrics.items():
        print(f"{k}: {v}")
        
    # Show plots
    analyzer.plot_results()
    
if __name__ == "__main__":
    main()
