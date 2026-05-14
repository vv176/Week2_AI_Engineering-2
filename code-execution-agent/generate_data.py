"""
Generates synthetic CSV data for QuickBite food delivery startup.
Run once to populate the data/ folder. All other scripts use these CSVs.
"""

import csv
import random
import os
from datetime import datetime, timedelta

random.seed(42)

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
os.makedirs(DATA_DIR, exist_ok=True)

# ─────────────────────────────────────────────
# CUSTOMERS (100 rows)
# ─────────────────────────────────────────────

CITIES = ["Delhi", "Mumbai", "Bangalore", "Hyderabad", "Pune"]
FIRST_NAMES = [
    "Aarav", "Vivaan", "Aditya", "Vihaan", "Arjun", "Sai", "Reyansh", "Ayaan",
    "Krishna", "Ishaan", "Ananya", "Diya", "Myra", "Sara", "Anika", "Isha",
    "Kavya", "Riya", "Zara", "Priya", "Rohan", "Karan", "Nikhil", "Rahul",
    "Amit", "Sneha", "Pooja", "Neha", "Meera", "Tanvi", "Vikram", "Suresh",
    "Deepak", "Manish", "Rajesh", "Sunita", "Geeta", "Lakshmi", "Divya", "Nisha"
]
LAST_NAMES = [
    "Sharma", "Verma", "Patel", "Gupta", "Singh", "Kumar", "Reddy", "Nair",
    "Joshi", "Iyer", "Mehta", "Shah", "Das", "Rao", "Pillai", "Chopra",
    "Malhotra", "Bhatia", "Saxena", "Agarwal"
]

customers = []
for i in range(1, 101):
    name = f"{random.choice(FIRST_NAMES)} {random.choice(LAST_NAMES)}"
    city = random.choice(CITIES)
    signup = datetime(2023, 1, 1) + timedelta(days=random.randint(0, 500))
    is_premium = random.random() < 0.25
    customers.append({
        "customer_id": f"C{i:03d}",
        "name": name,
        "city": city,
        "signup_date": signup.strftime("%Y-%m-%d"),
        "is_premium": is_premium
    })

with open(os.path.join(DATA_DIR, "customers.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["customer_id", "name", "city", "signup_date", "is_premium"])
    w.writeheader()
    w.writerows(customers)

# ─────────────────────────────────────────────
# RESTAURANTS (30 rows)
# ─────────────────────────────────────────────

CUISINES = ["North Indian", "South Indian", "Chinese", "Italian", "Fast Food",
            "Biryani", "Street Food", "Desserts", "Pizza", "Thai"]
RESTAURANT_NAMES = [
    "Spice Garden", "Tandoori Nights", "Wok Express", "Pizza Planet", "Burger Barn",
    "Biryani House", "Dosa Corner", "Pasta Palace", "Chaat Street", "Sweet Tooth",
    "Royal Kitchen", "Dragon Bowl", "Curry Leaf", "Grill Master", "Noodle Bar",
    "Kebab Factory", "Rice Bowl", "Shake Shack", "Momos Hub", "Sushi Point",
    "Dhaba Express", "Paneer Paradise", "Rolls King", "Cake Walk", "Tea Tales",
    "Mughlai Mahal", "Idli House", "Wrap It Up", "Frozen Delight", "Paratha Junction"
]

restaurants = []
for i in range(1, 31):
    restaurants.append({
        "restaurant_id": f"R{i:03d}",
        "name": RESTAURANT_NAMES[i - 1],
        "cuisine": random.choice(CUISINES),
        "city": random.choice(CITIES),
        "avg_rating": round(random.uniform(3.2, 4.9), 1)
    })

with open(os.path.join(DATA_DIR, "restaurants.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["restaurant_id", "name", "cuisine", "city", "avg_rating"])
    w.writeheader()
    w.writerows(restaurants)

# ─────────────────────────────────────────────
# RIDERS (20 rows)
# ─────────────────────────────────────────────

VEHICLES = ["Bike", "Scooter", "Bicycle", "EV Scooter"]

riders = []
for i in range(1, 21):
    name = f"{random.choice(FIRST_NAMES)} {random.choice(LAST_NAMES)}"
    riders.append({
        "rider_id": f"D{i:03d}",
        "name": name,
        "vehicle_type": random.choice(VEHICLES),
        "city": random.choice(CITIES),
        "total_deliveries": random.randint(50, 2000)
    })

with open(os.path.join(DATA_DIR, "riders.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["rider_id", "name", "vehicle_type", "city", "total_deliveries"])
    w.writeheader()
    w.writerows(riders)

# ─────────────────────────────────────────────
# MENU ITEMS (150 rows)
# ─────────────────────────────────────────────

CATEGORIES = ["Starter", "Main Course", "Dessert", "Beverage", "Snack", "Combo"]
ITEM_NAMES = [
    "Paneer Tikka", "Butter Chicken", "Veg Biryani", "Chicken Biryani", "Masala Dosa",
    "Gulab Jamun", "Mango Lassi", "Garlic Naan", "Dal Makhani", "Samosa",
    "Spring Roll", "Fried Rice", "Manchurian", "Pasta Alfredo", "Margherita Pizza",
    "Pepperoni Pizza", "Cheeseburger", "French Fries", "Cold Coffee", "Brownie",
    "Ice Cream Sundae", "Momos", "Chole Bhature", "Pav Bhaji", "Vada Pav",
    "Idli Sambar", "Rasgulla", "Chai", "Hakka Noodles", "Tandoori Roti",
    "Fish Curry", "Prawn Fry", "Mushroom Soup", "Caesar Salad", "Chocolate Cake",
    "Tiramisu", "Paneer Wrap", "Chicken Wrap", "Aloo Paratha", "Rajma Chawal"
]

menu_items = []
for i in range(1, 151):
    rest = random.choice(restaurants)
    menu_items.append({
        "item_id": f"M{i:03d}",
        "restaurant_id": rest["restaurant_id"],
        "item_name": random.choice(ITEM_NAMES),
        "price": random.choice([49, 79, 99, 129, 149, 179, 199, 249, 299, 349, 399, 449, 499]),
        "category": random.choice(CATEGORIES)
    })

with open(os.path.join(DATA_DIR, "menu_items.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["item_id", "restaurant_id", "item_name", "price", "category"])
    w.writeheader()
    w.writerows(menu_items)

# ─────────────────────────────────────────────
# ORDERS (500 rows)
# ─────────────────────────────────────────────

STATUSES = ["delivered", "delivered", "delivered", "delivered", "cancelled", "refunded"]

orders = []
for i in range(1, 501):
    cust = random.choice(customers)
    rest = random.choice(restaurants)
    order_date = datetime(2024, 1, 1) + timedelta(days=random.randint(0, 180))
    amount = random.randint(150, 1200)
    orders.append({
        "order_id": f"O{i:04d}",
        "customer_id": cust["customer_id"],
        "restaurant_id": rest["restaurant_id"],
        "order_date": order_date.strftime("%Y-%m-%d"),
        "total_amount": amount,
        "status": random.choice(STATUSES)
    })

with open(os.path.join(DATA_DIR, "orders.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["order_id", "customer_id", "restaurant_id", "order_date", "total_amount", "status"])
    w.writeheader()
    w.writerows(orders)

# ─────────────────────────────────────────────
# DELIVERIES (500 rows — one per order)
# Note: Intentionally using "pickup_ts" and "dropoff_ts" instead of
# obvious names like "pickup_time" / "delivery_time".
# This is a TEACHING MOMENT for self-correction in step 4.
# ─────────────────────────────────────────────

deliveries = []
for i, order in enumerate(orders, 1):
    rider = random.choice(riders)
    order_date = datetime.strptime(order["order_date"], "%Y-%m-%d")
    pickup_hour = random.randint(10, 22)
    pickup_min = random.randint(0, 59)
    pickup = order_date.replace(hour=pickup_hour, minute=pickup_min)
    delivery_mins = random.randint(15, 65)
    dropoff = pickup + timedelta(minutes=delivery_mins)
    distance = round(random.uniform(1.5, 15.0), 1)
    deliveries.append({
        "delivery_id": f"DL{i:04d}",
        "order_id": order["order_id"],
        "rider_id": rider["rider_id"],
        "pickup_ts": pickup.strftime("%Y-%m-%d %H:%M:%S"),
        "dropoff_ts": dropoff.strftime("%Y-%m-%d %H:%M:%S"),
        "distance_km": distance
    })

with open(os.path.join(DATA_DIR, "deliveries.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["delivery_id", "order_id", "rider_id", "pickup_ts", "dropoff_ts", "distance_km"])
    w.writeheader()
    w.writerows(deliveries)

# ─────────────────────────────────────────────

print("Data generated successfully!")
print(f"  customers.csv    : {len(customers)} rows")
print(f"  restaurants.csv  : {len(restaurants)} rows")
print(f"  riders.csv       : {len(riders)} rows")
print(f"  menu_items.csv   : {len(menu_items)} rows")
print(f"  orders.csv       : {len(orders)} rows")
print(f"  deliveries.csv   : {len(deliveries)} rows")
print(f"\nNote: deliveries.csv uses 'pickup_ts' and 'dropoff_ts' columns")
print(f"      (not 'pickup_time' / 'delivery_time') — intentional gotcha!")
