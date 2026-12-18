"""PART 2 — Data & Logic  (owner: Member 2)
Pure Python/pandas. NO Streamlit, NO AI calls in this file.
Public functions below are the CONTRACT: keep names, arguments and return shapes.
Working first versions are included so the whole app runs from hour 0 — improve freely inside."""
from math import isclose

import pandas as pd
from constants import (DATA_PATH, DROP_THRESHOLD, FAT_RS_PER_POINT, SNF_BASE, SNF_RS_PER_POINT,
                       DEFAULT_SNF, DEFAULT_MIDDLEMAN_RATE, FEED_ITEMS, FEED_FIXED_KG,
                       FEED_PER_LITRE_KG, MIN_CONCENTRATE_SHARE)


def load_data(path=DATA_PATH, shift_to_today: bool = True) -> pd.DataFrame:
    """Read data.csv. If shift_to_today, dates are moved so the last day == today (demo always 'live')."""
    df = pd.read_csv(path, parse_dates=["date"])
    if shift_to_today:
        df["date"] += pd.Timestamp.today().normalize() - df["date"].max()
    return df.sort_values(["date", "animal"]).reset_index(drop=True)


def add_entry(df, animal, morning, evening, fat_percent, temp_c, date=None, species=None):
    """Add/replace one animal's record for `date` (default today). Returns a NEW DataFrame."""
    date = pd.Timestamp(date or pd.Timestamp.today()).normalize()
    if species is None:
        known = df.loc[df["animal"] == animal, "species"]
        species = known.iloc[0] if len(known) else "buffalo"
    df = df[~((df["date"] == date) & (df["animal"] == animal))]
    row = {"date": date, "animal": animal, "species": species, "morning_litres": float(morning),
           "evening_litres": float(evening), "litres": round(float(morning) + float(evening), 2),
           "fat_percent": float(fat_percent), "temp_c": float(temp_c)}
    return pd.concat([df, pd.DataFrame([row])]).sort_values(["date", "animal"]).reset_index(drop=True)


def check_yield_drop(df) -> list:
    """Compare each animal's latest entry with the mean of up to 7 prior records.
    Returns [] if no alerts, else a list of dicts:
      {"animal","today_litres","avg_litres","drop_pct","temp_c"}   (drop_pct e.g. 21.8)"""
    alerts = []
    for animal, g in df.sort_values("date").groupby("animal"):
        if len(g) < 2:
            continue
        today, base = g.iloc[-1], g.iloc[:-1].tail(7)["litres"].mean()
        drop = (base - today["litres"]) / base if base > 0 else 0
        # A 12% drop can compute just below 0.12 in floating-point arithmetic.
        if drop >= DROP_THRESHOLD or isclose(drop, DROP_THRESHOLD, rel_tol=0.0, abs_tol=1e-12):
            alerts.append({"animal": animal, "today_litres": round(float(today["litres"]), 1),
                           "avg_litres": round(float(base), 1), "drop_pct": round(float(drop) * 100, 1),
                           "temp_c": float(today["temp_c"])})
    return alerts


def calc_rate_per_litre(fat_percent, snf_percent=DEFAULT_SNF) -> float:
    """Fair Rs/litre = fat% * FAT_RS_PER_POINT + SNF adjustment. 6.0% fat -> 210."""
    return round(fat_percent * FAT_RS_PER_POINT + (snf_percent - SNF_BASE) * SNF_RS_PER_POINT, 2)


def calc_fair_rate(litres, fat_percent, snf_percent=DEFAULT_SNF) -> float:
    """Return the total fair value in Rs for the given volume of milk."""
    return round(litres * calc_rate_per_litre(fat_percent, snf_percent), 2)


def calc_middleman_loss(litres, fat_percent, offered_rate, snf_percent=DEFAULT_SNF) -> dict:
    """Return the shortfall against the Dodhi's offer for one litre, one day, and 30 days."""
    fair_rate = calc_rate_per_litre(fat_percent, snf_percent)
    loss_per_litre = max(0.0, round(fair_rate - offered_rate, 2))
    daily_loss = loss_per_litre * litres
    return {
        "fair_rate": fair_rate,
        "offered_rate": offered_rate,
        "loss_per_litre": loss_per_litre,
        "loss_per_day": round(daily_loss, 2),
        "loss_per_month": round(daily_loss * 30, 2),
    }


def estimate_monthly_gain(df, offered_rate=DEFAULT_MIDDLEMAN_RATE) -> float:
    """Project 30 days of fair-rate gains using the latest day of farm data."""
    today = df[df["date"] == df["date"].max()]
    litres = float(today["litres"].sum())
    if litres == 0:
        return 0.0
    fat = float((today["litres"] * today["fat_percent"]).sum() / litres)  # litre-weighted fat
    return calc_middleman_loss(litres, fat, offered_rate)["loss_per_month"]


def calc_feed_plan(animal, milk_yield, daily_budget=None) -> dict:
    """Deterministic ration in kg for one animal. Concentrates (wanda, khal) are trimmed (not below
    MIN_CONCENTRATE_SHARE) if daily_budget (Rs) is tight; fodder/minerals are kept.
    If the budget cannot cover the minimum ration, return that ration with within_budget=False.
    Returns {"animal","milk_yield","items":{key:{"name_ur","name_en","total_kg","morning_kg",
    "evening_kg","cost_rs"}},"total_cost_rs","budget_rs","within_budget"}.
    This dict is what you pass as `feeds` to ai.get_feed_advice."""
    kg = dict(FEED_FIXED_KG)
    kg.update({k: v * milk_yield for k, v in FEED_PER_LITRE_KG.items()})
    cost = lambda k: kg[k] * FEED_ITEMS[k]["price"]
    total = sum(cost(k) for k in kg)
    if daily_budget is not None and total > daily_budget:
        conc = sum(cost(k) for k in FEED_PER_LITRE_KG)
        room = daily_budget - (total - conc)
        scale = min(1.0, max(MIN_CONCENTRATE_SHARE, room / conc if conc else 1.0))
        for k in FEED_PER_LITRE_KG:
            kg[k] *= scale
        total = sum(cost(k) for k in kg)
    items = {}
    for key, amount in kg.items():
        total_kg = round(amount, 6)
        portion_kg = total_kg / 2
        items[key] = {
            "name_ur": FEED_ITEMS[key]["ur"],
            "name_en": FEED_ITEMS[key]["en"],
            "total_kg": total_kg,
            "morning_kg": portion_kg,
            "evening_kg": portion_kg,
            "cost_rs": round(cost(key), 1),
        }
    within_budget = (
        daily_budget is None
        or total <= daily_budget
        or isclose(total, daily_budget, rel_tol=0.0, abs_tol=1e-9)
    )
    return {"animal": animal, "milk_yield": milk_yield, "items": items,
            "total_cost_rs": round(total, 1), "budget_rs": daily_budget,
            "within_budget": within_budget}
