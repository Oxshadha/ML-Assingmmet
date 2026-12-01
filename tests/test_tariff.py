"""Bill calculator checked against hand calculations with the PUCSL May-2026 domestic tariff."""
import pytest

from src.tariff import monthly_bill


@pytest.mark.parametrize("units, expected", [
    (0, 0 + 80),                                   # 0-30 block fixed charge
    (25, 25 * 5 + 80),                             # 125 + 80
    (50, 30 * 5 + 20 * 9 + 210),                   # 150 + 180 + 210
    (60, 30 * 5 + 30 * 9 + 210),
    (75, 60 * 14 + 15 * 20 + 400),                 # 61-180 schedule
    (100, 60 * 14 + 30 * 20 + 10 * 28 + 1000),
    (150, 60 * 14 + 30 * 20 + 30 * 28 + 30 * 44 + 1500),
    (180, 60 * 14 + 30 * 20 + 30 * 28 + 60 * 44 + 1500),
    (250, 180 * 32.5 + 70 * 100 + 2500),           # >180 schedule
])
def test_bill_matches_hand_calculation(units, expected):
    assert monthly_bill(units)["total_lkr"] == pytest.approx(expected)


def test_bill_increases_with_units():
    totals = [monthly_bill(u)["total_lkr"] for u in range(0, 400, 5)]
    assert all(b >= a for a, b in zip(totals, totals[1:]))


def test_negative_units_are_clipped():
    assert monthly_bill(-10)["units_kwh"] == 0
