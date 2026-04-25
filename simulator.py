import numpy as np
import random
from order import Order, LimitOrderBook

class MarketSimulator:
    def __init__(self, lob, num_steps=200, order_arrival_rate=1.0):
        self.lob = lob
        self.num_steps = num_steps
        self.order_id_counter = 1
        
        # We'll use these to track history for analysis (optional tracking here, main tracking is in trades_log)
        self.mid_price_history = []
        self.spread_history = []
        
    def generate_random_order(self):
        """Generates a realistic randomized order around the mid price."""
        mid = self.lob.get_mid_price()
        
        # 50/50 chance of buy or sell
        side = 'buy' if random.random() < 0.5 else 'sell'
        
        # Draw quantity from lognormal to represent many small orders and few large ones
        qty = int(np.random.lognormal(mean=3.0, sigma=1.0))
        qty = max(1, min(qty, 1000)) # clip between 1 and 1000
        
        # Decide if it's a market-crossing order or a passive limit order
        # 30% chance to cross the spread (aggressive), 70% passive
        is_aggressive = random.random() < 0.3
        
        if side == 'buy':
            # Aggressive: price is at or above best ask
            if is_aggressive and self.lob.get_best_ask() is not None:
                price = self.lob.get_best_ask() + round(random.uniform(0, 2), 2)
            else:
                # Passive: bid below or at mid
                price = mid - round(random.uniform(0.5, 5.0), 2)
        else: # sell
            if is_aggressive and self.lob.get_best_bid() is not None:
                price = self.lob.get_best_bid() - round(random.uniform(0, 2), 2)
            else:
                # Passive: ask above or at mid
                price = mid + round(random.uniform(0.5, 5.0), 2)
                
        # Round price to nearest tick (0.01)
        price = round(price, 2)
        
        order = Order(self.order_id_counter, side, price, qty)
        self.order_id_counter += 1
        return order

    def run(self):
        print(f"Starting simulation for {self.num_steps} steps...")
        
        for step in range(self.num_steps):
            # Generate and add a new order
            new_order = self.generate_random_order()
            self.lob.add_limit_order(new_order)
            
            # Sometimes cancel an order randomly (10% chance if there are active orders)
            if random.random() < 0.1 and self.lob.order_map:
                cancel_id = random.choice(list(self.lob.order_map.keys()))
                self.lob.cancel_order(cancel_id)
                
            # Track history for metrics
            mid = self.lob.get_mid_price()
            best_bid = self.lob.get_best_bid()
            best_ask = self.lob.get_best_ask()
            
            self.mid_price_history.append(mid)
            if best_bid and best_ask:
                self.spread_history.append(best_ask - best_bid)
            else:
                self.spread_history.append(None)
                
        print("Simulation complete.")

    @staticmethod
    def generate_csv_orders(filename, num_orders, starting_mid=1500.0):
        """Generates a sequence of randomized orders and saves them to a CSV."""
        import csv
        
        mid = starting_mid
        best_ask = mid + 1.0
        best_bid = mid - 1.0
        
        with open(filename, mode='w', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(['order_id', 'side', 'price', 'quantity'])
            
            for i in range(1, num_orders + 1):
                side = 'buy' if random.random() < 0.5 else 'sell'
                qty = int(np.random.lognormal(mean=3.0, sigma=1.0))
                qty = max(1, min(qty, 1000))
                
                is_aggressive = random.random() < 0.3
                
                if side == 'buy':
                    if is_aggressive:
                        price = best_ask + round(random.uniform(0, 2), 2)
                        mid = price # move mid
                        best_ask = price + 1.0
                    else:
                        price = mid - round(random.uniform(0.5, 5.0), 2)
                        best_bid = max(best_bid, price)
                else: 
                    if is_aggressive:
                        price = best_bid - round(random.uniform(0, 2), 2)
                        mid = price
                        best_bid = price - 1.0
                    else:
                        price = mid + round(random.uniform(0.5, 5.0), 2)
                        best_ask = min(best_ask, price)
                        
                price = round(price, 2)
                writer.writerow([i, side, price, qty])
        
        print(f"Generated {num_orders} orders to '{filename}'.")

    @staticmethod
    def run_from_csv(filename, lob):
        """Reads orders from a CSV and feeds them into the Limit Order Book."""
        import csv
        print(f"Loading orders from '{filename}' into LOB...")
        
        count = 0
        with open(filename, mode='r') as file:
            reader = csv.DictReader(file)
            for row in reader:
                order = Order(
                    int(row['order_id']), 
                    row['side'], 
                    float(row['price']), 
                    int(row['quantity'])
                )
                lob.add_limit_order(order)
                count += 1
                
        print(f"Simulation complete: Ingested {count} orders from CSV.")
