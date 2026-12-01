"""Estimate the AC part of a home's electricity use from 15-minute readings (notebook 08).

An AC shows up as a *run*: >= 1 hour of continuous load above 0.8 kW between 18:00 and 06:00.
The AC part of each run interval is the load above the home's own night baseline (10th percentile).
Validated in notebook 08 against survey-reported AC hours (Spearman rho = 0.46).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import GROUP


def ac_energy(r: pd.DataFrame) -> pd.DataFrame:
    """r: cleaned readings (household_ID, ts, kw) of complete days. Returns per-home estimates."""
    r = r.sort_values([GROUP, "ts"])
    days = r.groupby(GROUP, observed=True).ts.apply(lambda s: s.dt.floor("D").nunique())
    h = r.ts.dt.hour
    n = r[(h >= 18) | (h < 6)].copy()
    step = n.ts.diff().dt.total_seconds().eq(900) & n[GROUP].eq(n[GROUP].shift())
    on = n.kw > 0.8
    run_id = (on & ~(on.shift(fill_value=False) & step)).cumsum().where(on)
    run_len = n.assign(run=run_id).groupby([GROUP, "run"], observed=True).kw.transform("size") * 0.25
    in_run = on & (run_len >= 1.0)
    base = n.groupby(GROUP, observed=True).kw.transform(lambda s: s.quantile(.10))
    ac_kwh = np.where(in_run, (n.kw - base).clip(lower=0) * 0.25, 0.0)
    out = pd.DataFrame({
        "ac_kwh_day": pd.Series(ac_kwh, index=n.index).groupby(n[GROUP], observed=True).sum() / days,
        "ac_hours_week": in_run.groupby(n[GROUP], observed=True).sum() * 0.25 / days * 7,
        "total_kwh_day": r.groupby(GROUP, observed=True).kw.sum() * 0.25 / days,
        "days": days,
    })
    return out.fillna(0)
