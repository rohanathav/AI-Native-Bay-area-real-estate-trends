import pandas as pd

DATA_PATH = "data/bay_area_prices.csv"

def run_data_agent(city: str) -> dict:
    df = pd.read_csv(DATA_PATH)
    city_df = df[df["city"].str.lower() == city.lower()]

    if city_df.empty:
        return {"error": "No data found"}

    return {
        "city": city,
        "data": city_df.to_dict(orient="records")
    }
