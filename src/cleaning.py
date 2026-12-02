'''
clean(...) : selects the features used in the project, removes invalid listings and outliers,
             creates n_nights, days_til_checkin, is_house, neighbourhood dummies and log transforms.
             The reasoning behind each step is in notebooks/01_eda.ipynb
'''

import numpy as np
import pandas as pd


def clean(df):
    features_to_keep = ['last_scraped', 
                        'neighbourhood_cleansed', 
                        'latitude', 
                        'longitude',
                        'property_type', 
                        'accommodates', 
                        'bathrooms_text', 
                        'bedrooms', 
                        'beds',
                        'price_quote_checkin_date', 
                        'price_quote_checkout_date', 
                        'price_quote_price_per_night']
    df_c = df[features_to_keep].copy()

    # removing listings hwre price is nan
    df_c = df_c.loc[df_c['price_quote_price_per_night'].notna()]
    df_c = df_c.rename(columns = {'price_quote_price_per_night' : 'price_per_night'})

    # Property_type : keep property types that are relativly standard for city
    entire_space = [
        "Entire rental unit", "Entire condo", "Entire home", "Entire townhouse",
        "Entire loft", "Entire villa", "Entire serviced apartment", "Entire guest suite",
        "Entire guesthouse", "Tiny home", "Entire cabin",
    ]
    df_c = df_c[df_c["property_type"].isin(entire_space)]
    #replace categories with home = 1 apt = 0 
    homes = [
        "Entire home", "Entire townhouse", "Entire villa",
        "Entire guesthouse", "Tiny home", "Entire cabin",
    ]
    df_c["property_type"] = df_c["property_type"].isin(homes).astype(int)
    df_c = df_c.rename(columns={"property_type": "is_house"})

    # Bathrooms: take out the number from text and remove listings with 0 bathrooms
    df_c["bathrooms"] = df_c["bathrooms_text"].str.extract(r"(\d+\.?\d*)")[0].astype(float)
    df_c.loc[df_c["bathrooms_text"] == "Half-bath", "bathrooms"] = 0.5
    df_c = df_c[df_c["bathrooms"] > 0]
    df_c = df_c.drop(columns=["bathrooms_text"])

    # Nights: create a column with number of nights base on checkin and checout and cut off long term stays
    df_c['price_quote_checkin_date'] = pd.to_datetime(df_c['price_quote_checkin_date'])
    df_c['price_quote_checkout_date'] = pd.to_datetime(df_c['price_quote_checkout_date'])

    df_c['n_nights'] = (df_c['price_quote_checkout_date'] - df_c['price_quote_checkin_date']).dt.days
    df_c = df_c[df_c['n_nights'] <= 28]

    # Days until checkin:
    df_c['last_scraped'] = pd.to_datetime(df_c['last_scraped'])
    df_c['days_til_checkin'] = (df_c['price_quote_checkin_date'] - df_c['last_scraped']).dt.days
    df_c = df_c.drop(columns = ['last_scraped'])

    df_c = df_c.drop(columns = ['price_quote_checkout_date', 'price_quote_checkin_date'])

    # removing outliers in price
    cutoff = df_c['price_per_night'].quantile(0.99)
    df_c = df_c.loc[df_c['price_per_night'] <= cutoff]

    #cutoff for listings with more than 12 accomodations
    df_c = df_c[df_c["accommodates"] <= 12]

    # Neighbourhoods: remove spacing in values 
    df_c["neighbourhood_cleansed"] = (df_c["neighbourhood_cleansed"].str.strip().str.replace(" ", "_"))
    df_c['neighbourhood_grouped'] = df_c['neighbourhood_cleansed'].replace({
        "Stovner": "Stovner/Grorud/Alna",
        "Grorud": "Stovner/Grorud/Alna",
        "Alna": "Stovner/Grorud/Alna",
    })
    df_c = df_c[df_c['neighbourhood_cleansed'] != 'Marka'].copy()

    # Neighbourhood dummies: one column per grouped neighbourhood, Sentrum = baseline (no column)
    dummies = pd.get_dummies(df_c['neighbourhood_grouped'], prefix="dummy", dtype=int)
    dummies = dummies.drop(columns="dummy_Sentrum")
    df_c = pd.concat([df_c, dummies], axis=1)

    #transformation of accomodates, days until checkin and price
    df_c['log_price'] = np.log(df_c['price_per_night'])
    df_c['accommodates_log'] = np.log(df_c['accommodates'])
    # log1p = log(1 + x), since some listings have 0 days until checkin
    df_c['days_til_checkin_log'] = np.log1p(df_c['days_til_checkin'])

    return df_c


if __name__ == "__main__":
    from pathlib import Path

    PROJECT_ROOT = Path(__file__).resolve().parents[1]
    RAW_DATA = PROJECT_ROOT / "data" / "raw" / "listings.csv"
    PROCESSED_DATA = PROJECT_ROOT / "data" / "processed" / "listings_clean.csv"

    df = pd.read_csv(RAW_DATA)
    df_clean = clean(df)
    PROCESSED_DATA.parent.mkdir(parents=True, exist_ok=True)
    df_clean.to_csv(PROCESSED_DATA, index=False)
    print(df_clean.columns.to_list())








