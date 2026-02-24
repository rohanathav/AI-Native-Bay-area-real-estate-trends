import os
import sqlite3
import logging
from datetime import datetime

import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s")
log = logging.getLogger(__name__)

REDFIN_URL = (
    "https://redfin-public-data.s3.us-west-2.amazonaws.com"
    "/redfin_market_tracker/zip_code_market_tracker.tsv000.gz"
)

# Redfin metro names covering the four Bay Area regions:
#   SF + Peninsula  → "San Francisco, CA"
#   East Bay        → "Oakland, CA"
#   South Bay       → "San Jose, CA"
#   North Bay       → "San Rafael, CA", "Santa Rosa, CA", "Napa, CA", "Vallejo, CA"
BAY_AREA_METROS = {
    "San Francisco, CA",
    "Oakland, CA",
    "San Jose, CA",
    "San Rafael, CA",
    "Santa Rosa, CA",
    "Napa, CA",
    "Vallejo, CA",
}

PROPERTY_TYPES = {"Single Family Residential", "Condo/Co-op", "Townhouse"}

# Columns we care about — everything else is dropped to keep SQLite small
COLUMNS = [
    "PERIOD_BEGIN",
    "PERIOD_END",
    "REGION",           # zip code
    "CITY",
    "STATE_CODE",
    "PARENT_METRO_REGION",
    "PROPERTY_TYPE",
    # price
    "MEDIAN_SALE_PRICE",
    "MEDIAN_LIST_PRICE",
    "MEDIAN_PPSF",
    # activity
    "HOMES_SOLD",
    "INVENTORY",
    "NEW_LISTINGS",
    "PENDING_SALES",
    "MONTHS_OF_SUPPLY",
    # market health
    "MEDIAN_DOM",
    "AVG_SALE_TO_LIST",
    "SOLD_ABOVE_LIST",
    "PRICE_DROPS",
    "OFF_MARKET_IN_TWO_WEEKS",
    # year-over-year changes
    "MEDIAN_SALE_PRICE_YOY",
    "MEDIAN_PPSF_YOY",
    "HOMES_SOLD_YOY",
    "INVENTORY_YOY",
    "MEDIAN_DOM_YOY",
    # month-over-month changes
    "MEDIAN_SALE_PRICE_MOM",
    "INVENTORY_MOM",
    "LAST_UPDATED",
]

DB_PATH = "data/redfin.db"
CHUNK_SIZE = 100_000


def download_and_filter() -> pd.DataFrame:
    """Stream the Redfin gz file in chunks, keep only Bay Area rows."""
    log.info("Downloading Redfin zip code data (this may take a minute)...")

    frames = []
    chunks = pd.read_csv(
        REDFIN_URL,
        sep="\t",
        compression="gzip",
        chunksize=CHUNK_SIZE,
        on_bad_lines="skip",
        low_memory=False,
    )

    for i, chunk in enumerate(chunks):
        # Filter rows
        mask = (
            chunk["PARENT_METRO_REGION"].isin(BAY_AREA_METROS)
            & chunk["PROPERTY_TYPE"].isin(PROPERTY_TYPES)
        )
        filtered = chunk[mask]

        if not filtered.empty:
            # Keep only the columns we need (drop any missing ones gracefully)
            available = [c for c in COLUMNS if c in filtered.columns]
            frames.append(filtered[available])

        if (i + 1) % 10 == 0:
            log.info(f"  Processed {(i + 1) * CHUNK_SIZE:,} rows...")

    if not frames:
        raise ValueError(
            "No Bay Area data found. Metro region names may have changed — "
            "check BAY_AREA_METROS against the actual data."
        )

    df = pd.concat(frames, ignore_index=True)
    log.info(f"Filtered to {len(df):,} Bay Area rows across {df['REGION'].nunique()} zip codes")
    return df


def load_to_sqlite(df: pd.DataFrame) -> None:
    """Drop and recreate the housing_market table, then add indexes."""
    os.makedirs("data", exist_ok=True)

    # Lowercase all column names and rename REGION → zip_code for clarity
    df.columns = [c.lower() for c in df.columns]
    df = df.rename(columns={"region": "zip_code"})

    # Strip "Zip Code: " prefix that Redfin includes in the REGION field
    df["zip_code"] = df["zip_code"].str.replace("Zip Code: ", "", regex=False)

    conn = sqlite3.connect(DB_PATH)
    try:
        conn.execute("DROP TABLE IF EXISTS housing_market")
        df.to_sql("housing_market", conn, if_exists="replace", index=False)

        conn.execute("CREATE INDEX idx_zip    ON housing_market(zip_code)")
        conn.execute("CREATE INDEX idx_city   ON housing_market(city)")
        conn.execute("CREATE INDEX idx_period ON housing_market(period_begin)")
        conn.execute("CREATE INDEX idx_type   ON housing_market(property_type)")
        conn.commit()
    finally:
        conn.close()

    log.info(f"Loaded {len(df):,} rows into {DB_PATH}")


def run() -> None:
    start = datetime.now()
    df = download_and_filter()
    load_to_sqlite(df)
    elapsed = int((datetime.now() - start).total_seconds())
    log.info(f"Done in {elapsed}s")


if __name__ == "__main__":
    run()
