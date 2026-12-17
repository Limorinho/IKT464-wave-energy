import numpy as np
import pandas as pd
import pytest

from wave_energy.buoy import circular_mean_deg, to_hourly
from wave_energy.stats import agreement, angle_diff_deg


def test_agreement_known_values():
    obs = np.array([1.0, 2.0, 3.0, 4.0])
    s = agreement(obs + 0.5, obs)
    assert s["bias"] == pytest.approx(0.5)
    assert s["rmse"] == pytest.approx(0.5)
    assert s["r"] == pytest.approx(1.0)
    assert s["scatter_index"] == pytest.approx(0.0)


def test_agreement_ignores_nan():
    s = agreement([1.0, np.nan, 3.0, 4.0], [1.0, 2.0, np.nan, 4.0])
    assert s["n"] == 2


def test_angles_wrap():
    assert circular_mean_deg([350, 10]) == pytest.approx(0.0, abs=1e-9) or circular_mean_deg([350, 10]) == pytest.approx(360.0)
    assert angle_diff_deg(10, 350) == pytest.approx(20)
    assert angle_diff_deg(170, 10, period=180) == pytest.approx(-20)


def test_to_hourly_centring_and_min_records():
    # Records ending 00:30..01:20. Hour 01:00 takes those ending in (00:30, 01:30],
    # i.e. 00:40..01:20 (5 records); hour 00:00 gets only the 00:30 record and is dropped.
    t = pd.date_range("2024-01-01 00:30", "2024-01-01 01:20", freq="10min")
    df = pd.DataFrame({"Hm0": np.arange(len(t), dtype=float), "Mdir": 0.0}, index=t)
    h = to_hourly(df, min_records=4)
    assert list(h.index) == [pd.Timestamp("2024-01-01 01:00")]
    assert h.loc["2024-01-01 01:00", "n_records"] == 5
    assert h.loc["2024-01-01 01:00", "Hm0"] == pytest.approx(np.mean([1, 2, 3, 4, 5]))


def test_parse_dap_ascii():
    from wave_energy.nora3_cache import parse_dap_ascii
    text = """Dataset {
} x;
---------------------------------------------
time[2]
1.0, 2.0

hs.hs[2][1][2]
[0][0], 1.5, 2.5
[1][0], 3.5, -9999999.0

hs.time[2]
1.0, 2.0

hs.rlat[1]
0.1

hs.rlon[2]
0.2, 0.3

"""
    out = parse_dap_ascii(text)
    assert out["time"].tolist() == [1.0, 2.0]
    assert out["hs"].shape == (2, 1, 2)
    assert out["hs"][1, 0, 0] == 3.5
    assert "rlat" not in out
