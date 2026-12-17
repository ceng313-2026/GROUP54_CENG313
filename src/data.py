"""Loading and preprocessing functions for the Forecasting Sticker Sales data."""
import pandas as pd
import requests
import holidays

CATEGORIES = ["country", "store", "product"]
FEATURES = CATEGORIES + ["year", "month", "weekday", "dayofyear"]


def load_data(data_dir="data"):
    """Read the train and test CSV files and parse their date columns."""
    train = pd.read_csv(f"{data_dir}/train.csv", parse_dates=["date"])
    test = pd.read_csv(f"{data_dir}/test.csv", parse_dates=["date"])
    return train, test


def preprocess(df):
    """Split the date into year, month, weekday and day-of-year columns, and mark the label columns as categories."""
    df = df.copy()
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["weekday"] = df["date"].dt.dayofweek
    df["dayofyear"] = df["date"].dt.dayofyear
    for c in CATEGORIES:
        df[c] = df[c].astype("category")
    return df
    
COUNTRY_CODES = {"Canada": "CAN", "Finland": "FIN", "Italy": "ITA",
                 "Kenya": "KEN", "Norway": "NOR", "Singapore": "SGP"}


def load_gdp(start=2010, end=2019):
    """Download GDP per capita (current US$) from the World Bank; use the saved copy if the API is unavailable."""
    codes = ";".join(COUNTRY_CODES.values())
    url = (f"https://api.worldbank.org/v2/country/{codes}/indicator/NY.GDP.PCAP.CD"
           f"?date={start}:{end}&format=json&per_page=100")
    try:
        rows = requests.get(url, timeout=30).json()[1]
    except Exception:
        print("World Bank API unavailable, using the saved copy in external/gdp_per_capita.csv")
        return pd.read_csv("external/gdp_per_capita.csv")
    code_to_name = {v: k for k, v in COUNTRY_CODES.items()}
    return pd.DataFrame({
        "country": [code_to_name[r["countryiso3code"]] for r in rows],
        "year": [int(r["date"]) for r in rows],
        "gdp": [r["value"] for r in rows],
    })

def add_gdp(df, gdp):
    """Attach each row's GDP per capita for its country and year."""
    df = df.copy()
    df["year"] = df["date"].dt.year
    return df.merge(gdp, on=["country", "year"], how="left")

HOLIDAY_CODES = {"Canada": "CA", "Finland": "FI", "Italy": "IT",
                 "Kenya": "KE", "Norway": "NO", "Singapore": "SG"}


def add_holidays(df, max_days=10):
    """Add the number of days since the last public holiday in each row's country, capped at max_days."""
    hol = pd.DataFrame(
        [(country, day) for country, code in HOLIDAY_CODES.items()
         for day in holidays.country_holidays(code, years=range(2009, 2020))],
        columns=["country", "holiday"])
    hol["holiday"] = pd.to_datetime(hol["holiday"]).astype(df["date"].dtype)
    hol = hol.sort_values("holiday")
    out = pd.merge_asof(df.sort_values("date"), hol, left_on="date", right_on="holiday", by="country")
    out["days_after_holiday"] = (out["date"] - out["holiday"]).dt.days.clip(upper=max_days).fillna(max_days)
    return out.drop(columns="holiday").sort_values("id").reset_index(drop=True)
