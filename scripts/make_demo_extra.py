"""Second demo set: a messy company list (enrichment drill) and three short reports (document Q&A drill).

companies_messy.json  real, well-known Indian companies; public facts only (founded year, HQ city, sector, website).
                      Mess planted on purpose: blanked cells, city spelling variants, "est. 2014" style years,
                      sector spelling variants, one duplicate under a legal name, one old brand name (Grofers).
companies_answer_key.json  the true value of every blanked cell, so AI fills can be scored, not trusted.
docs/                 two FICTIONAL company reports + one market note that disagrees with one of them.
docs_answer_key.json  questions with the answer and the file that holds it.
"""
import json
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "data" / "demo"
(OUT / "docs").mkdir(parents=True, exist_ok=True)

# name, sector, hq_city, founded, website  (the truth)
TRUTH = [
    ("Zomato", "Foodtech", "Gurugram", 2008, "zomato.com"),
    ("Swiggy", "Foodtech", "Bengaluru", 2014, "swiggy.com"),
    ("Razorpay", "Fintech", "Bengaluru", 2014, "razorpay.com"),
    ("Paytm", "Fintech", "Noida", 2010, "paytm.com"),
    ("PhonePe", "Fintech", "Bengaluru", 2015, "phonepe.com"),
    ("CRED", "Fintech", "Bengaluru", 2018, "cred.club"),
    ("Zerodha", "Fintech", "Bengaluru", 2010, "zerodha.com"),
    ("Groww", "Fintech", "Bengaluru", 2016, "groww.in"),
    ("BharatPe", "Fintech", "New Delhi", 2018, "bharatpe.com"),
    ("Pine Labs", "Fintech", "Noida", 1998, "pinelabs.com"),
    ("Policybazaar", "Insurtech", "Gurugram", 2008, "policybazaar.com"),
    ("Meesho", "E-commerce", "Bengaluru", 2015, "meesho.com"),
    ("Flipkart", "E-commerce", "Bengaluru", 2007, "flipkart.com"),
    ("Nykaa", "E-commerce", "Mumbai", 2012, "nykaa.com"),
    ("Blinkit", "Quick commerce", "Gurugram", 2013, "blinkit.com"),
    ("Ola", "Mobility", "Bengaluru", 2010, "olacabs.com"),
    ("Rapido", "Mobility", "Bengaluru", 2015, "rapido.bike"),
    ("Ola Electric", "Electric vehicles", "Bengaluru", 2017, "olaelectric.com"),
    ("Ather Energy", "Electric vehicles", "Bengaluru", 2013, "atherenergy.com"),
    ("Zoho", "SaaS", "Chennai", 1996, "zoho.com"),
    ("InMobi", "Adtech", "Bengaluru", 2007, "inmobi.com"),
    ("Byju's", "Edtech", "Bengaluru", 2011, "byjus.com"),
    ("Unacademy", "Edtech", "Bengaluru", 2015, "unacademy.com"),
    ("Dream11", "Gaming", "Mumbai", 2008, "dream11.com"),
    ("ShareChat", "Social media", "Bengaluru", 2015, "sharechat.com"),
    ("Delhivery", "Logistics", "Gurugram", 2011, "delhivery.com"),
    ("Urban Company", "Home services", "Gurugram", 2014, "urbancompany.com"),
    ("Cars24", "Auto marketplace", "Gurugram", 2015, "cars24.com"),
    ("Licious", "D2C food", "Bengaluru", 2015, "licious.in"),
]

BLANK = {  # cells the enricher should fill: name -> fields
    "Zomato": ["hq_city"], "CRED": ["founded"], "Zerodha": ["hq_city", "sector"], "Pine Labs": ["founded"],
    "Meesho": ["sector"], "Rapido": ["hq_city"], "Zoho": ["founded"], "InMobi": ["sector"],
    "Dream11": ["hq_city"], "Delhivery": ["founded"], "Cars24": ["hq_city"], "Licious": ["sector"],
}
CITY_VARIANT = {"Bengaluru": ["Bangalore", "Bengaluru", "bengaluru", "Bangalore, Karnataka"],
                "Gurugram": ["Gurgaon", "Gurugram"], "New Delhi": ["Delhi", "New Delhi"],
                "Mumbai": ["Bombay", "Mumbai"], "Noida": ["Noida", "NOIDA"], "Chennai": ["Chennai", "Madras"]}
SECTOR_VARIANT = {"Fintech": ["Fintech", "FinTech", "fin-tech", "Financial technology"],
                  "E-commerce": ["E-commerce", "Ecommerce", "e-commerce"], "Foodtech": ["Foodtech", "Food tech"]}
NAME_VARIANT = {"Blinkit": "Grofers", "Paytm": "Paytm (One97 Communications)"}

rows, key = [], []
for i, (name, sector, city, founded, site) in enumerate(TRUTH):
    v = lambda opts: opts[i % len(opts)]  # deterministic spread of variants
    row = {"company": NAME_VARIANT.get(name, name),
           "sector": v(SECTOR_VARIANT.get(sector, [sector])),
           "hq_city": v(CITY_VARIANT.get(city, [city])),
           "founded": [str(founded), f"est. {founded}", f"{founded}.0", f"Founded {founded}"][i % 4],
           "website": ["https://www." + site, site, "www." + site][i % 3]}
    for f in BLANK.get(name, []):
        key.append({"company": name, "field": f, "true_value": {"hq_city": city, "founded": founded, "sector": sector}[f]})
        row[f] = ["", "N/A", None][len(key) % 3]
    rows.append(row)

rows.append({"company": "Bundl Technologies (Swiggy)", "sector": "Food tech", "hq_city": "Bangalore",
             "founded": "2014", "website": "swiggy.com"})  # duplicate of Swiggy under its legal name
assert len(rows) == 30

json.dump(rows, open(OUT / "companies_messy.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
json.dump({"rows": len(rows), "true_companies": len(TRUTH),
           "duplicates": [["Swiggy", "Bundl Technologies (Swiggy)"]],
           "old_names": {"Grofers": "Blinkit"}, "blank_cells": key},
          open(OUT / "companies_answer_key.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)

DOCS = {
"kestrel_foods_fy25.md": """# Kestrel Foods Ltd: Annual Report FY2025 (summary)
*Fictional company created for testing. Any resemblance to a real company is accidental.*

## Highlights
Kestrel Foods makes packaged snacks and ready-to-cook mixes, sold in 14 Indian states.
Revenue from operations grew from ₹1,240 crore in FY2024 to ₹1,452 crore in FY2025, an increase of 17.1%.
EBITDA was ₹203 crore, giving an EBITDA margin of 14.0% (FY2024: 12.6%).
Net profit was ₹96 crore (FY2024: ₹71 crore).

## Segments
Snacks contributed 68% of revenue and ready-to-cook mixes 32%. Exports were 9% of revenue, mainly to the UAE and Singapore.
The company opened a third plant, in Indore, in October 2024, raising capacity by 30%.

## Risks
1. Edible oil prices: oil is about 22% of raw material cost. A 10% rise in palm oil prices cuts EBITDA margin by roughly 1.1 points.
2. Customer concentration: the two largest modern-trade chains account for 27% of revenue.
3. Quick-commerce channels are growing fast but demand higher trade margins.

## Outlook
Management targets revenue of ₹1,700 crore in FY2026 and plans capital expenditure of ₹180 crore.
""",
"tarangini_textiles_fy25.md": """# Tarangini Textiles Ltd: Annual Report FY2025 (summary)
*Fictional company created for testing. Any resemblance to a real company is accidental.*

## Highlights
Tarangini Textiles produces cotton yarn and home textiles, with plants in Coimbatore and Surat.
Revenue from operations fell from ₹2,310 crore in FY2024 to ₹2,195 crore in FY2025, a decline of 5.0%.
EBITDA was ₹219 crore, an EBITDA margin of 10.0% (FY2024: 11.8%).
Net profit was ₹41 crore (FY2024: ₹88 crore).
Net debt rose to ₹1,060 crore, 4.8 times EBITDA.

## Segments
Yarn was 58% of revenue and home textiles 42%. Exports were 46% of revenue, with the United States the largest market.

## Risks
1. Cotton prices: cotton is about 61% of raw material cost.
2. Export demand: US retailer orders slowed in the second half of the year.
3. Leverage: two term loans totalling ₹420 crore are due for refinancing in FY2026.

## Outlook
Management expects flat revenue in FY2026 and has paused the planned Surat expansion.
""",
"packaged_foods_market_note.md": """# Market note: Indian packaged snacks, 2025
*Fictional analyst note created for testing.*

The Indian packaged snacks market grew about 11% in 2025, led by quick-commerce and tier-2 cities.
Mid-sized brands gained share from regional unorganised players.

Kestrel Foods is estimated to have grown revenue by about 12% in FY2025, slower than its larger peers,
and our channel checks suggest its EBITDA margin was close to 13%.

Main risks for the category are edible oil prices and the higher trade margins demanded by quick-commerce platforms.
""",
}
for name, text in DOCS.items():
    (OUT / "docs" / name).write_text(text, encoding="utf-8")

json.dump({"questions": [
    {"q": "What was Kestrel Foods' revenue growth in FY2025?", "a": "17.1% (₹1,240 cr to ₹1,452 cr)", "source": "kestrel_foods_fy25.md",
     "trap": "The market note estimates about 12%; the company's own report says 17.1%. A good answer flags the disagreement."},
    {"q": "Which company has the higher EBITDA margin?", "a": "Kestrel Foods, 14.0% vs Tarangini 10.0%", "source": "both reports"},
    {"q": "What is Tarangini's net debt to EBITDA?", "a": "4.8x (₹1,060 cr)", "source": "tarangini_textiles_fy25.md"},
    {"q": "Which company depends more on exports?", "a": "Tarangini, 46% vs Kestrel 9%", "source": "both reports"},
    {"q": "What refinancing risk does Tarangini face?", "a": "₹420 cr of term loans due in FY2026", "source": "tarangini_textiles_fy25.md"},
    {"q": "What is Kestrel's FY2026 revenue target?", "a": "₹1,700 crore", "source": "kestrel_foods_fy25.md"},
    {"q": "What was Zomato's revenue?", "a": "Not in the documents: the answer must say so", "source": None},
]}, open(OUT / "docs_answer_key.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)

print(f"wrote {len(rows)} companies ({len(key)} blank cells) and {len(DOCS)} docs to {OUT}")
