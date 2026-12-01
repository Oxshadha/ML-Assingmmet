"""Sri Lankan domestic (D-1) electricity bill calculator.

Rates: PUCSL "Approved Tariff, Effective from 11th May 2026" (Annex 2, 30-day
billing cycle). The PUCSL November 2026 decision kept these tariffs unchanged.
Taxes (e.g. SSCL) are not included.
Source: https://www.pucsl.gov.lk/end-user-tariff-decisions/
"""
from __future__ import annotations

TARIFF_NAME = "PUCSL domestic D-1, effective 11 May 2026"

# (upper kWh limit of block, LKR per kWh)
_LOW_USE = [(30, 5.00), (60, 9.00)]                       # total <= 60 kWh
_LOW_USE_FIXED = [(30, 80.0), (60, 210.0)]
_MID_USE = [(60, 14.00), (90, 20.00), (120, 28.00), (180, 44.00)]  # 61-180 kWh
_MID_USE_FIXED = [(60, 0.0), (90, 400.0), (120, 1000.0), (180, 1500.0)]
_HIGH_USE = [(180, 32.50), (float("inf"), 100.00)]        # > 180 kWh
_HIGH_USE_FIXED = 2500.0


def _energy(units: float, blocks) -> float:
    cost, lower = 0.0, 0.0
    for upper, rate in blocks:
        if units <= lower:
            break
        cost += (min(units, upper) - lower) * rate
        lower = upper
    return cost


def _fixed(units: float, table) -> float:
    for upper, charge in table:
        if units <= upper:
            return charge
    return table[-1][1]


def monthly_bill(units: float) -> dict:
    """Return energy charge, fixed charge and total (LKR) for a 30-day month."""
    units = max(0.0, float(units))
    if units <= 60:
        energy, fixed, band = _energy(units, _LOW_USE), _fixed(units, _LOW_USE_FIXED), "0-60 kWh"
    elif units <= 180:
        energy, fixed, band = _energy(units, _MID_USE), _fixed(units, _MID_USE_FIXED), "61-180 kWh"
    else:
        energy, fixed, band = _energy(units, _HIGH_USE), _HIGH_USE_FIXED, "Above 180 kWh"
    return {"units_kwh": round(units, 1), "band": band, "energy_charge_lkr": round(energy, 2),
            "fixed_charge_lkr": fixed, "total_lkr": round(energy + fixed, 2),
            "tariff": TARIFF_NAME}
