"""Turn 15-minute readings into one row of load-signature features per home.

Every cleaning choice is a parameter so notebooks 03-04 can test it by cross-validation:
  min_readings_per_day : keep only days with at least this many of 96 readings
  spike_rule           : how to treat implausible readings ("none", "drop>15", "cap_p999")
  max_days             : use only the first N days of each meter (how much history is needed?)
  months               : restrict to these calendar months (None = all)

Physical meaning of the windows (from notebook 02):
  night   22:00-05:00   ACs run while people sleep; solar produces nothing
  evening 18:00-22:00   people come home; cooling starts
  day     10:00-16:00   reference period (affected by solar)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.config import GROUP

HOT, COOL = {3, 4, 5}, {11, 12, 1}

# Final model inputs chosen in notebook 04: everything except the solar-export features and the
# solar-sensitive night_to_day ratio (both added nothing and risk a "solar → AC" shortcut).
MODEL_FEATURES = [
    "mean_kw", "std_kw", "p95_kw", "p99_kw",
    "night_kw", "night_share_gt1kw", "night_share_gt1_5kw",
    "evening_kw", "evening_share_gt1kw", "evening_share_gt1_5kw", "day_kw",
    "night_kw_hot", "night_kw_cool", "night_hot_minus_cool",
    "pf_loaded",
    "night_run_mean_h", "night_run_max_h", "nights_with_1h_run_share", "night_switch_on_per_night",
    "night_excess_kw", "night_base_kw", "evening_ramp_kw",
]


@dataclass
class FeatureConfig:
    min_readings_per_day: int = 90
    spike_rule: str = "drop>15"
    max_days: int | None = None
    months: tuple | None = None
    advanced: bool = True        # behavioural "how an AC runs" features (notebook 04)


def clean_readings(r: pd.DataFrame, cfg: FeatureConfig) -> pd.DataFrame:
    r = r[r.kw.notna()].copy()
    if cfg.spike_rule == "drop>15":
        r = r[r.kw <= 15]
    elif cfg.spike_rule == "cap_p999":
        cap = r.groupby(GROUP, observed=True).kw.transform(lambda s: s.quantile(.999))
        r["kw"] = np.minimum(r.kw, cap)
    if cfg.months is not None:
        r = r[r.ts.dt.month.isin(cfg.months)]
    r["day"] = r.ts.dt.floor("D")
    per_day = r.groupby([GROUP, "day"], observed=True).kw.transform("size")
    r = r[per_day >= cfg.min_readings_per_day]
    if cfg.max_days is not None:
        first = r.groupby(GROUP, observed=True).day.transform("min")
        r = r[(r.day - first).dt.days < cfg.max_days]
    return r


def household_features(r: pd.DataFrame, cfg: FeatureConfig | None = None) -> pd.DataFrame:
    """r: readings with household_ID, ts, kw, pf, kw_export. Returns one row per home."""
    cfg = cfg or FeatureConfig()
    r = clean_readings(r, cfg)
    h, m = r.ts.dt.hour, r.ts.dt.month
    r["night"] = (h >= 22) | (h < 5)
    r["evening"] = (h >= 18) & (h < 22)
    r["daytime"] = (h >= 10) & (h < 16)
    r["hot"], r["cool"] = m.isin(HOT), m.isin(COOL)
    r["gt1"], r["gt15"] = r.kw > 1.0, r.kw > 1.5
    r["pf_ok"] = r.pf.between(0.01, 1.0) & (r.kw > 0.8)
    g = r.groupby(GROUP, observed=True)

    f = pd.DataFrame({
        "n_days": g.day.nunique(),
        "mean_kw": g.kw.mean(), "std_kw": g.kw.std(),
        "p95_kw": g.kw.quantile(.95), "p99_kw": g.kw.quantile(.99),
    })

    def window(mask, name):
        gw = r[mask].groupby(GROUP, observed=True)
        f[f"{name}_kw"] = gw.kw.mean()
        f[f"{name}_share_gt1kw"] = gw.gt1.mean()
        f[f"{name}_share_gt1_5kw"] = gw.gt15.mean()

    window(r.night, "night")
    window(r.evening, "evening")
    f["day_kw"] = r[r.daytime].groupby(GROUP, observed=True).kw.mean()
    f["night_kw_hot"] = r[r.night & r.hot].groupby(GROUP, observed=True).kw.mean()
    f["night_kw_cool"] = r[r.night & r.cool].groupby(GROUP, observed=True).kw.mean()
    f["night_hot_minus_cool"] = f.night_kw_hot - f.night_kw_cool
    f["night_to_day"] = f.night_kw / f.day_kw.clip(lower=1e-3)
    f["pf_loaded"] = r[r.pf_ok].groupby(GROUP, observed=True).pf.mean()
    exp = r.kw_export.clip(lower=0) if "kw_export" in r else pd.Series(0.0, index=r.index)
    f["solar_export_kwh_day"] = (exp * 0.25).groupby(r[GROUP], observed=True).sum() / f.n_days
    f["exports_solar"] = (f.solar_export_kwh_day > 0.05).astype(int)
    if cfg.advanced:
        f = f.join(behaviour_features(r))
    return f


def behaviour_features(r: pd.DataFrame) -> pd.DataFrame:
    """How the load behaves at night, the time ACs run and solar produces nothing.

    * compressor runs : consecutive 15-min intervals above 0.8 kW (an AC runs for long stretches;
                        a kettle or iron does not)
    * switch-on events: a jump of +0.6 to +2.5 kW between consecutive readings (compressor start)
    * excess night load: night power above the home's own night baseline (10th percentile),
                        which removes the fridge/standby load so big homes are not confused with AC homes
    * evening ramp    : evening power minus daytime power
    """
    n = r[r.night].sort_values([GROUP, "ts"])
    hh = n[GROUP]
    step = n.ts.diff().dt.total_seconds().eq(900) & hh.eq(hh.shift())
    on = n.kw > 0.8
    new_run = on & ~(on.shift(fill_value=False) & step)
    run_id = new_run.cumsum().where(on)
    runs = n.assign(run=run_id).dropna(subset=["run"]).groupby([GROUP, "run"], observed=True).size() * 0.25
    run_stats = runs.groupby(level=0, observed=True).agg(night_run_mean_h="mean", night_run_max_h="max")
    nights = n.groupby(GROUP, observed=True).day.nunique()
    long_runs = runs[runs >= 1.0].groupby(level=0, observed=True).size()
    jump = n.kw.diff().where(step)
    events = (jump.between(0.6, 2.5)).groupby(hh, observed=True).sum()
    base = n.groupby(GROUP, observed=True).kw.transform(lambda s: s.quantile(.10))
    out = pd.DataFrame(index=nights.index)
    out = out.join(run_stats)
    out["nights_with_1h_run_share"] = (long_runs / nights).reindex(out.index).fillna(0).clip(upper=1)
    out["night_switch_on_per_night"] = (events / nights).reindex(out.index)
    out["night_excess_kw"] = (n.kw - base).groupby(hh, observed=True).mean()
    out["night_base_kw"] = base.groupby(hh, observed=True).first()
    eve = r[r.evening].groupby(GROUP, observed=True).kw.mean()
    day = r[r.daytime].groupby(GROUP, observed=True).kw.mean()
    out["evening_ramp_kw"] = (eve - day).reindex(out.index)
    out[["night_run_mean_h", "night_run_max_h"]] = out[["night_run_mean_h", "night_run_max_h"]].fillna(0)
    return out
