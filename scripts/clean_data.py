"""
BUAN/ECON 381 project - data cleaning script.
Turns the two untouched raw files in data/raw/ into the cleaned files in data/clean/.
Every step here is also listed in codebook.md.

Run from the project folder:  python scripts/clean_data.py
"""
import pandas as pd

RAW = "data/raw/"
CLEAN = "data/clean/"

# ---------------------------------------------------------------
# 1. REGRESSION: San Diego Airbnb listings -> nightly price
# ---------------------------------------------------------------
air = pd.read_csv(RAW + "Regression-SDAirBnB.csv")
log = [("Raw file", len(air))]

air = air.drop_duplicates()
log.append(("R1 Drop exact duplicate rows", len(air)))

# An investor who buys a house rents the whole home, so keep only that product.
air = air[air["Room_Type"] == "Entire home/apt"]
log.append(("R2 Keep Entire home/apt listings only", len(air)))

# 8 rows have Beach = 0 and No_Beach = 0 (no region assigned).
air = air[(air["Beach"] + air["No_Beach"]) == 1]
log.append(("R3 Drop rows with no region flag", len(air)))

# Prices above $1,000/night include placeholder values such as $24,999.
air = air[air["Price"] <= 1000]
log.append(("R4 Drop listings priced above $1,000 per night", len(air)))

# Minimum stays above 30 nights are monthly rentals, a different market.
air = air[air["Minimum_Nights"] <= 30]
log.append(("R5 Drop listings with a minimum stay above 30 nights", len(air)))

# An entire home with zero bathrooms is a data-entry error.
air = air[air["Bathrooms"] > 0]
log.append(("R6 Drop entire homes with 0 bathrooms", len(air)))

reg_cols = ["Price", "Bathrooms", "Bedrooms", "Accommodates", "Beds",
            "Beach", "Latitude", "Longitude", "Minimum_Nights", "Neighbourhood"]
air = air[reg_cols].reset_index(drop=True)
air.insert(0, "row_id", range(1, len(air) + 1))
air.to_csv(CLEAN + "airbnb_clean.csv", index=False)

# ---------------------------------------------------------------
# 2. CLASSIFICATION: Resort Hotel bookings -> canceled (0/1)
# ---------------------------------------------------------------
hot = pd.read_csv(RAW + "Classification-hotels.csv", low_memory=False)
log.append(("Raw hotel file", len(hot)))

# The resort hotel is the closer match to a beach vacation rental.
hot = hot[hot["hotel"] == "Resort Hotel"]
log.append(("C1 Keep Resort Hotel bookings only", len(hot)))

hot = hot.drop_duplicates()
log.append(("C2 Drop exact duplicate rows", len(hot)))

hot = hot[hot["adr"] > 0]
log.append(("C3 Drop bookings with a daily rate of 0 or less", len(hot)))

hot = hot[hot["country"].notna() & hot["children"].notna()]
log.append(("C4 Drop rows with missing country or children", len(hot)))

hot = hot[hot["adults"] > 0]
log.append(("C5 Drop bookings with 0 adults", len(hot)))

# Derived inputs (all known when the booking is made)
hot["nights"] = hot["stays_in_weekend_nights"] + hot["stays_in_week_nights"]
hot["domestic"] = (hot["country"] == "PRT").astype(int)
hot["online_ta"] = (hot["market_segment"] == "Online TA").astype(int)

# A random sample keeps live computation in the browser fast.
hot = hot.sample(n=2000, random_state=381)
log.append(("C6 Random sample of 2,000 bookings (random_state = 381)", len(hot)))

cls_cols = ["is_canceled", "lead_time", "adr", "nights", "total_of_special_requests",
            "previous_cancellations", "adults", "domestic", "online_ta", "is_repeated_guest"]
hot = hot[cls_cols].reset_index(drop=True)
hot.insert(0, "row_id", range(1, len(hot) + 1))
hot.to_csv(CLEAN + "hotels_clean.csv", index=False)

for step, n in log:
    print(f"{step:<60} rows = {n:,}")
print("Share canceled in cleaned sample:", round(hot["is_canceled"].mean(), 4))
