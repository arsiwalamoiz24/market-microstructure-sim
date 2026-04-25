import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

class SlippageAnalyzer:
    def __init__(self, lob):
        self.lob = lob
        self.trades = lob.get_trades_df()
        
    def get_metrics(self):
        """Computes summary metrics for the simulation."""
        if self.trades.empty:
            return {"Total Trades": 0, "Error": "No trades executed."}
            
        total_trades = len(self.trades)
        total_volume = self.trades['quantity'].sum()
        
        # VWAP = sum(price * qty) / sum(qty)
        vwap = (self.trades['price'] * self.trades['quantity']).sum() / total_volume
        
        # Avg slippage
        avg_slippage = self.trades['slippage'].mean()
        
        # Avg market impact
        avg_impact = self.trades['impact'].mean()
        
        return {
            "Total Trade Executions": total_trades,
            "Total Volume Traded": total_volume,
            "VWAP": round(vwap, 2),
            "Avg Slippage (bps)": round(avg_slippage, 2),
            "Avg Market Impact (%)": round(avg_impact, 2)
        }
        
    def plot_results(self):
        if self.trades.empty:
            print("No trades to plot.")
            return
            
        fig, axs = plt.subplots(1, 3, figsize=(18, 5))
        
        # 1. Slippage Distribution Histogram
        axs[0].hist(self.trades['slippage'], bins=20, color='skyblue', edgecolor='black')
        axs[0].set_title('Slippage Distribution (bps)')
        axs[0].set_xlabel('Slippage (bps)')
        axs[0].set_ylabel('Frequency')
        axs[0].grid(axis='y', alpha=0.75)
        
        # 2. Execution Prices & Trade Sizes
        axs[1].scatter(self.trades.index, self.trades['price'], 
                       s=np.sqrt(self.trades['quantity'])*2, # Size based on quantity
                       c=self.trades['side'].map({'buy':'green', 'sell':'red'}),
                       alpha=0.6)
        axs[1].set_title('Execution Prices Over Time')
        axs[1].set_xlabel('Trade Occurrence #')
        axs[1].set_ylabel('Price')
        axs[1].grid(True, alpha=0.3)
        # Adding VWAP line
        vwap = (self.trades['price'] * self.trades['quantity']).sum() / self.trades['quantity'].sum()
        axs[1].axhline(y=vwap, color='purple', linestyle='--', label=f'VWAP ({vwap:.2f})')
        axs[1].legend()
        
        # 3. Market Impact vs Trade Size
        axs[2].scatter(self.trades['quantity'], self.trades['impact'], alpha=0.7, color='orange')
        axs[2].set_title('Market Impact vs. Trade Quantity')
        axs[2].set_xlabel('Trade Quantity')
        axs[2].set_ylabel('Market Impact (%) Depth consumed')
        axs[2].grid(True, alpha=0.3)
        
        plt.tight_layout()
        print("Opening analysis plots...")
        plt.show()
