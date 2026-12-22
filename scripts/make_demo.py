"""Generate a deliberately messy sales file with KNOWN problems, so cleaning and anomaly detection can be verified.
Planted: name/city spelling variants, mixed date formats, currency strings (₹, lakh, k), N/A tokens,
exact duplicates, near-duplicates, and 4 extreme orders. Answer key → data/demo/sales_answer_key.json"""
import json
import random
import sys
sys.stdout.reconfigure(encoding='utf-8')
from datetime import date, timedelta
from pathlib import Path

random.seed(42)
OUT = Path(__file__).resolve().parent.parent / "data" / "demo"
OUT.mkdir(parents=True, exist_ok=True)

customers = {
    "Reliance Retail": ["Reliance Retail Ltd", "reliance retail", "Reliance Retail Pvt. Ltd.", "RELIANCE RETAIL"],
    "Tata Consumer": ["Tata Consumer", "Tata Consumer Products Ltd", "tata consumer"],
    "Nykaa": ["Nykaa", "nykaa ", "Nykaa Pvt Ltd"],
    "Zepto": ["Zepto", "ZEPTO", "Zepto Private Limited"],
    "BigBasket": ["BigBasket", "Big Basket", "bigbasket"],
    "Swiggy Instamart": ["Swiggy Instamart", "swiggy instamart"],
    "DMart": ["DMart", "D-Mart", "dmart"],
    "Meesho": ["Meesho", "meesho"],
}
cities = {"Mumbai": ["Mumbai", "mumbai", " MUMBAI"], "Delhi": ["Delhi", "delhi", "New Delhi"],
          "Bengaluru": ["Bengaluru", "bengaluru", "Bangaluru"], "Pune": ["Pune", "pune"], "Hyderabad": ["Hyderabad", "hyderabad"]}
region = {"Mumbai": "West", "Pune": "West", "Delhi": "North", "Bengaluru": "South", "Hyderabad": "South"}
products = {"Cold Brew 250ml": 120, "Protein Bar": 80, "Green Tea 100g": 210, "Oat Milk 1L": 190, "Trail Mix 200g": 150}


def fmt_date(d):
    return random.choice([d.strftime("%d/%m/%Y"), d.strftime("%Y-%m-%d"), d.strftime("%d-%b-%Y"), d.strftime("%b %d, %Y")])


def fmt_amount(x):
    r = random.random()
    if r < 0.35: return f"₹{x:,.0f}"
    if r < 0.5: return f"Rs. {x:.0f}"
    if r < 0.6 and x >= 100000: return f"{x/100000:.2f} lakh"
    if r < 0.7 and x >= 1000: return f"{x/1000:.1f}k"
    return f"{x:.0f}"


rows, start = [], date(2025, 1, 1)
for i in range(420):
    cust = random.choice(list(customers))
    city = random.choice(list(cities))
    prod = random.choice(list(products))
    d = start + timedelta(days=random.randint(0, 364))
    units = max(1, int(random.gauss(60, 18)) + (d.month * 3))  # gentle upward trend through the year
    amount = units * products[prod] * random.uniform(0.92, 1.08)
    rows.append({"Order ID": f"ORD-{10000+i}", "Order Date": fmt_date(d), "Customer Name": random.choice(customers[cust]),
                 "City": random.choice(cities[city]), "Region": region[city], "Product": prod,
                 "Units": str(units), "Amount": fmt_amount(amount), "Sales Rep": random.choice(["Asha", "Vikram", "Neha", "N/A", "Rohan"])})

anomaly_ids = []
for i in (37, 150, 288, 401):  # planted extreme orders
    rows[i]["Units"] = str(int(rows[i]["Units"]) * 25)
    rows[i]["Amount"] = f"₹{float(rows[i]['Units']) * 200:,.0f}"
    anomaly_ids.append(rows[i]["Order ID"])

for i in random.sample(range(420), 25):  # placeholders
    rows[i][random.choice(["City", "Sales Rep", "Product"])] = random.choice(["N/A", "-", "null", ""])

dupes = [dict(rows[i]) for i in random.sample(range(420), 12)]  # exact duplicates
rows += dupes
random.shuffle(rows)

import csv
with open(OUT / "sales_messy.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

json.dump({"rows_written": len(rows), "exact_duplicates": 12, "planted_anomaly_order_ids": anomaly_ids,
           "true_customers": len(customers), "true_cities": len(cities)},
          open(OUT / "sales_answer_key.json", "w"), indent=2)
print(f"wrote {len(rows)} rows → {OUT / 'sales_messy.csv'}; anomalies {anomaly_ids}")
