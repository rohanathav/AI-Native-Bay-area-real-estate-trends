import sqlite3
import json
from langchain_core.tools import tool

DB_PATH = "data/redfin.db"

# Mapping of major Bay Area cities to their zip codes
CITY_TO_ZIPS = {
    # South Bay
    "mountain view":        ["94040", "94041", "94043"],
    "palo alto":            ["94301", "94303", "94304", "94306"],
    "sunnyvale":            ["94085", "94086", "94087", "94089"],
    "santa clara":          ["95050", "95051", "95054"],
    "cupertino":            ["95014"],
    "los altos":            ["94022", "94024"],
    "los gatos":            ["95030", "95032"],
    "campbell":             ["95008"],
    "milpitas":             ["95035"],
    "saratoga":             ["95070"],
    "san jose":             ["95101", "95110", "95112", "95116", "95117", "95118",
                             "95119", "95120", "95121", "95122", "95123", "95124",
                             "95125", "95126", "95127", "95128", "95129", "95130",
                             "95131", "95132", "95133", "95134", "95135", "95136",
                             "95138", "95139", "95148"],
    # East Bay
    "fremont":              ["94536", "94538", "94539", "94555"],
    "newark":               ["94560"],
    "union city":           ["94587"],
    "hayward":              ["94541", "94542", "94544", "94545"],
    "oakland":              ["94601", "94602", "94603", "94605", "94606", "94607",
                             "94608", "94609", "94610", "94611", "94612", "94619", "94621"],
    "berkeley":             ["94702", "94703", "94704", "94705", "94710"],
    "alameda":              ["94501", "94502"],
    "san leandro":          ["94577", "94578", "94579"],
    "pleasanton":           ["94566", "94588"],
    "livermore":            ["94550", "94551"],
    "walnut creek":         ["94595", "94596", "94597", "94598"],
    "concord":              ["94518", "94519", "94520", "94521"],
    "richmond":             ["94801", "94803", "94804", "94805"],
    # Peninsula / SF
    "san francisco":        ["94102", "94103", "94104", "94105", "94107", "94108",
                             "94109", "94110", "94111", "94112", "94114", "94115",
                             "94116", "94117", "94118", "94121", "94122", "94123",
                             "94124", "94127", "94131", "94132", "94133", "94134"],
    "daly city":            ["94014", "94015"],
    "south san francisco":  ["94080"],
    "san bruno":            ["94066"],
    "millbrae":             ["94030"],
    "burlingame":           ["94010"],
    "san mateo":            ["94401", "94402", "94403", "94404"],
    "foster city":          ["94404"],
    "belmont":              ["94002"],
    "san carlos":           ["94070"],
    "redwood city":         ["94061", "94062", "94063", "94065"],
    "menlo park":           ["94025"],
    "atherton":             ["94027"],
    "woodside":             ["94062"],
    # North Bay
    "san rafael":           ["94901", "94903"],
    "novato":               ["94945", "94947", "94949"],
    "petaluma":             ["94952", "94954"],
    "santa rosa":           ["95401", "95403", "95404", "95405", "95407"],
    "napa":                 ["94558", "94559"],
    "vallejo":              ["94589", "94590", "94591", "94592"],
}


@tool
def lookup_zip_codes(city_or_area: str) -> str:
    """Look up zip codes for a Bay Area city or neighborhood name.

    Use this when the user provides a city or area name but no zip code.
    Returns a list of zip codes for that location.

    Args:
        city_or_area: City or area name (e.g. 'Mountain View', 'Palo Alto', 'Oakland')
    """
    query = city_or_area.lower().strip()

    # Exact match
    if query in CITY_TO_ZIPS:
        return json.dumps({"city": city_or_area, "zip_codes": CITY_TO_ZIPS[query]})

    # Partial match
    matches = {c: z for c, z in CITY_TO_ZIPS.items() if query in c or c in query}
    if matches:
        all_zips = list({z for zips in matches.values() for z in zips})
        return json.dumps({"city": city_or_area, "zip_codes": all_zips})

    # Fall back to DB metro region search
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute(
        "SELECT DISTINCT zip_code FROM housing_market WHERE LOWER(parent_metro_region) LIKE ? LIMIT 20",
        (f"%{query}%",)
    ).fetchall()
    conn.close()

    if rows:
        return json.dumps({"city": city_or_area, "zip_codes": [r[0] for r in rows]})

    return json.dumps({
        "error": f"Could not find zip codes for '{city_or_area}'. "
                 "Try a different city name or provide a zip code directly."
    })


@tool
def get_market_data(zip_code: str, property_type: str, num_periods: int = 8) -> str:
    """Fetch recent housing market data for a specific zip code and property type.

    Returns the most recent data periods with price, inventory, and market health metrics.

    Args:
        zip_code: 5-digit zip code (e.g. '94043')
        property_type: One of 'Single Family Residential', 'Condo/Co-op', 'Townhouse'
        num_periods: Number of recent 3-month periods to return (default 8 = ~2 years of history)
    """
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute("""
        SELECT period_begin, period_end,
               median_sale_price, median_list_price, median_ppsf,
               homes_sold, inventory, new_listings, median_dom,
               avg_sale_to_list, sold_above_list, months_of_supply,
               median_sale_price_yoy, median_sale_price_mom, inventory_yoy
        FROM housing_market
        WHERE zip_code = ? AND property_type = ?
        ORDER BY period_begin DESC
        LIMIT ?
    """, (zip_code, property_type, num_periods)).fetchall()
    conn.close()

    if not rows:
        return json.dumps({"error": f"No data for zip {zip_code} / {property_type}. "
                                    "Try a different zip code or property type."})

    columns = [
        "period_begin", "period_end",
        "median_sale_price", "median_list_price", "median_ppsf",
        "homes_sold", "inventory", "new_listings", "median_dom",
        "avg_sale_to_list", "sold_above_list", "months_of_supply",
        "median_sale_price_yoy", "median_sale_price_mom", "inventory_yoy",
    ]
    return json.dumps({
        "zip_code": zip_code,
        "property_type": property_type,
        "periods": [dict(zip(columns, row)) for row in rows],
    }, default=str)
