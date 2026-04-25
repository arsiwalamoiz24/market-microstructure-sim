from datetime import datetime
import heapq
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

class Order:
    def __init__(self, order_id, side, price, quantity):
        self.order_id = order_id
        self.side = side
        self.price = price
        self.quantity = quantity
        self.timestamp = datetime.now()

    def __repr__(self):
        return f"ID: {self.order_id} side: {self.side} price: {self.price} quantity: {self.quantity}"

class LimitOrderBook:
    def __init__(self, starting_price=1500.0):
        # Bids: stored as tuples (-price, timestamp, order_id, quantity)
        # Using -price because heapq is a min-heap, so we want the highest bid price at the top.
        self.bids = []
        # Asks: stored as tuples (price, timestamp, order_id, quantity)
        self.asks = []
        
        # Maps order_id -> Order object, allowing quick lookups and lazy deletion
        self.order_map = {}
        self.cancelled_orders = set()
        
        # Track executions using a native python list for speed and type safety
        self.trades_list = []
        self.current_price = starting_price

    def get_trades_df(self):
        """Converts the trades list to a pandas DataFrame and ensures correct dtypes."""
        df = pd.DataFrame(self.trades_list, columns=['timestamp', 'price', 'quantity', 'slippage', 'impact', 'side'])
        if not df.empty:
            df['quantity'] = pd.to_numeric(df['quantity'])
            df['price'] = pd.to_numeric(df['price'])
        return df

    def get_best_bid(self):
        self._clean_top_bid()
        if self.bids:
            return -self.bids[0][0]
        return None

    def get_best_ask(self):
        self._clean_top_ask()
        if self.asks:
            return self.asks[0][0]
        return None

    def get_mid_price(self):
        best_bid = self.get_best_bid()
        best_ask = self.get_best_ask()
        if best_bid and best_ask:
            return (best_bid + best_ask) / 2.0
        return self.current_price

    def _clean_top_bid(self):
        # Remove cancelled orders from the top of the bids heap (lazy deletion)
        while self.bids and self.bids[0][2] in self.cancelled_orders:
            heapq.heappop(self.bids)

    def _clean_top_ask(self):
        # Remove cancelled orders from the top of the asks heap (lazy deletion)
        while self.asks and self.asks[0][2] in self.cancelled_orders:
            heapq.heappop(self.asks)

    def cancel_order(self, order_id):
        if order_id in self.order_map:
            self.cancelled_orders.add(order_id)
            del self.order_map[order_id]
            return True
        return False

    def get_total_depth(self, side):
        # Returns the total volume currently sitting on either the bid or ask side
        if side == 'buy':
            return sum([qty for _, _, oid, qty in self.bids if oid not in self.cancelled_orders])
        elif side == 'sell':
            return sum([qty for _, _, oid, qty in self.asks if oid not in self.cancelled_orders])
        return 0

    def displaybook(self, levels=5):
        # Lazy clean before displaying
        bids_copy = [-x[0] for x in self.bids if x[2] not in self.cancelled_orders]
        asks_copy = [x[0] for x in self.asks if x[2] not in self.cancelled_orders]

        bid_levels = {}
        for neg_price, ts, oid, qty in [x for x in self.bids if x[2] not in self.cancelled_orders]:
            price = -neg_price
            bid_levels[price] = bid_levels.get(price, 0) + qty
            
        ask_levels = {}
        for price, ts, oid, qty in [x for x in self.asks if x[2] not in self.cancelled_orders]:
            ask_levels[price] = ask_levels.get(price, 0) + qty

        print("\n=== Order Book ===")
        print("Asks (Sell): ")
        # Show lowest asks first, limited by levels
        for price in sorted(ask_levels)[:levels][::-1]:
            print(f"Price: {price:8.2f} | Qty: {ask_levels[price]}")
            
        print(f"--- Mid Price: {self.get_mid_price():8.2f} ---")
        
        print("Bids (Buy): ")
        # Show highest bids first, limited by levels
        for price in sorted(bid_levels, reverse=True)[:levels]:
            print(f"Price: {price:8.2f} | Qty: {bid_levels[price]}")
        print("==================\n")

    def add_limit_order(self, incoming_order):
        if incoming_order.side not in ['buy', 'sell']:
            raise ValueError("side must be 'buy' or 'sell'")
        
        remaining_quantity = incoming_order.quantity
        arrival_mid_price = self.get_mid_price()
        
        if incoming_order.side == 'buy':
            # Try to match against asks
            remaining_quantity = self.match_buy(incoming_order, arrival_mid_price)
            
            # If anything left, add to bids
            if remaining_quantity > 0:
                remaining_order = Order(
                    incoming_order.order_id,
                    incoming_order.side,
                    incoming_order.price,
                    remaining_quantity
                )
                remaining_order.timestamp = incoming_order.timestamp
                heapq.heappush(self.bids, (-remaining_order.price, remaining_order.timestamp, remaining_order.order_id, remaining_quantity))
                self.order_map[incoming_order.order_id] = remaining_order
                
        elif incoming_order.side == 'sell':
            # Try to match against bids
            remaining_quantity = self.match_sell(incoming_order, arrival_mid_price)
            
            # If anything left, add to asks
            if remaining_quantity > 0:
                remaining_order = Order(
                    incoming_order.order_id,
                    incoming_order.side,
                    incoming_order.price,
                    remaining_quantity
                )
                remaining_order.timestamp = incoming_order.timestamp
                heapq.heappush(self.asks, (remaining_order.price, remaining_order.timestamp, remaining_order.order_id, remaining_quantity))
                self.order_map[incoming_order.order_id] = remaining_order
        
        # Update current price if trades happened
        if self.trades_list:
            self.current_price = self.trades_list[-1]['price']

    def match_buy(self, incoming_order, arrival_mid_price):
        remaining_quantity = incoming_order.quantity
        total_ask_depth_before = self.get_total_depth('sell')
        
        self._clean_top_ask()
        # While there are asks and the best ask is less than or equal to what we're willing to pay
        while self.asks and self.asks[0][0] <= incoming_order.price and remaining_quantity > 0:
            ask_price, ask_ts, ask_id, ask_qty = heapq.heappop(self.asks)
            
            # Double-check it wasn't cancelled
            if ask_id in self.cancelled_orders:
                self._clean_top_ask()
                continue
                
            trade_qty = min(remaining_quantity, ask_qty)
            trade_price = ask_price
            trade_time = datetime.now()
            
            # Slippage in basis points
            slippage = abs(trade_price - arrival_mid_price) / arrival_mid_price * 10000 
            # Simple market impact (%)
            impact = (trade_qty / total_ask_depth_before * 100) if total_ask_depth_before > 0 else 100.0

            self.trades_list.append({
                'timestamp': trade_time,
                'price': trade_price,
                'quantity': trade_qty,
                'slippage': slippage,
                'impact': impact,
                'side': 'buy'
            })
            
            remaining_quantity -= trade_qty
            ask_qty -= trade_qty
            
            # If ask still has quantity left, push it back
            if ask_qty > 0:
                heapq.heappush(self.asks, (ask_price, ask_ts, ask_id, ask_qty))
            else:
                if ask_id in self.order_map:
                    del self.order_map[ask_id]
                    
            self._clean_top_ask()
            
        return remaining_quantity

    def match_sell(self, incoming_order, arrival_mid_price):
        remaining_quantity = incoming_order.quantity
        total_bid_depth_before = self.get_total_depth('buy')
        
        self._clean_top_bid()
        # While there are bids and the best bid is greater than or equal to what we're willing to sell for
        while self.bids and -self.bids[0][0] >= incoming_order.price and remaining_quantity > 0:
            neg_bid_price, bid_ts, bid_id, bid_qty = heapq.heappop(self.bids)
            bid_price = -neg_bid_price
            
            # Double-check it wasn't cancelled
            if bid_id in self.cancelled_orders:
                self._clean_top_bid()
                continue
                
            trade_qty = min(remaining_quantity, bid_qty)
            trade_price = bid_price
            trade_time = datetime.now()
            
            # Slippage in basis points
            slippage = abs(trade_price - arrival_mid_price) / arrival_mid_price * 10000 
            # Simple market impact (%)
            impact = (trade_qty / total_bid_depth_before * 100) if total_bid_depth_before > 0 else 100.0

            self.trades_list.append({
                'timestamp': trade_time,
                'price': trade_price,
                'quantity': trade_qty,
                'slippage': slippage,
                'impact': impact,
                'side': 'sell'
            })
            
            remaining_quantity -= trade_qty
            bid_qty -= trade_qty
            
            # If bid still has quantity left, push it back
            if bid_qty > 0:
                heapq.heappush(self.bids, (-bid_price, bid_ts, bid_id, bid_qty))
            else:
                if bid_id in self.order_map:
                    del self.order_map[bid_id]
                    
            self._clean_top_bid()
            
        return remaining_quantity

if __name__ == "__main__":
    lob = LimitOrderBook(starting_price=1500.0)
    
    # Standing ask
    ask_order = Order(100, 'sell', 1498.0, 80)
    lob.add_limit_order(ask_order)
    
    # Standing bid
    bid_order = Order(101, 'buy', 1490.0, 50)
    lob.add_limit_order(bid_order)
    
    # Incoming buy that crosses the ask
    buy_order = Order(1, 'buy', 1500.0, 120) 
    lob.add_limit_order(buy_order)
    
    # Incoming sell that crosses the resulting bid
    sell_order = Order(2, 'sell', 1490.0, 30)
    lob.add_limit_order(sell_order)
    
    print("\nAfter crossing trades:")
    lob.displaybook()
    print("\nTrades log:")
    print(lob.get_trades_df())