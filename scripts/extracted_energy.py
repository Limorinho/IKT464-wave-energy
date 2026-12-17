"""From wave height to wave energy, and to the energy a device could extract.

Uses the hourly NORA3 series at the three region centres, 2020-2025.

1. Wave height -> wave power (theoretical resource, per metre of wave crest):
   P = rho g^2/(64 pi) Hs^2 Te in deep water (about 0.49 Hs^2 Te kW/m), and the finite-depth
   version actually used (wave_power.finite_depth_power). Shown as P against Hs, with lines of
   constant Te.
2. Where the energy comes from: share of the yearly energy per Hs class (0.5 m bins).
3. Yearly energy per metre of wave crest [MWh/m/year] per region, and the part a device could
   extract. Extraction is described with the capture width ratio CWR (Babarit 2015):
   extracted power = CWR x P x device width. CWR depends strongly on the device and the sea state;
   the values used here (CAPTURE_WIDTH_RATIOS) are ASSUMPTIONS for illustration and must be replaced
   by values for a chosen device type (Babarit 2015) or by a device power matrix.

Usage:  uv run python scripts/extracted_energy.py
Outputs: figures/wave_height_to_energy.png, data/processed/wave_height_to_energy.json
"""

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from wave_energy.config import DATA_PROCESSED, FIGURES, load_config
from wave_energy.wave_power import deep_water_power

CAPTURE_WIDTH_RATIOS = [0.1, 0.2, 0.3]   # ASSUMED range, to be replaced (see docstring)
REGION_LABEL = {"south_sn2": "South (SN2)", "west_stad": "West (Stad)", "north_lofoten": "North (Lofoten)"}


def main():
    cfg = load_config()
    start, end = pd.Timestamp(cfg["dataset"]["start"]), pd.Timestamp(cfg["dataset"]["end"])
    h = pd.read_parquet(DATA_PROCESSED / f"nora3_regions_hourly_{start:%Y}_{end:%Y}.parquet")
    years = (end - start).days / 365.25 + 1 / 365.25

    fig, axs = plt.subplots(1, 3, figsize=(18, 5.6))
    ax = axs[0]
    for r, g in h.groupby("region"):
        ax.scatter(g.hs, g.P_finite_kWm, s=1, alpha=0.08, label=REGION_LABEL[r])
    hs = np.linspace(0, 14, 200)
    for te in (6, 9, 12, 15):
        ax.plot(hs, deep_water_power(hs, te) / 1e3, "k-", lw=0.8)
        ax.text(hs[-1] * 0.93, deep_water_power(hs[-1] * 0.93, te) / 1e3, f"Te = {te} s", fontsize=8, ha="right",
                va="bottom", rotation=0)
    ax.set(xlabel="significant wave height Hs [m]", ylabel="wave power [kW per m of crest]", xlim=(0, 14), ylim=(0, 1500),
           title="1. Wave height -> wave power\n(dots: NORA3 hourly; lines: 0.49·Hs²·Te)")
    leg = ax.legend(fontsize=8, markerscale=8, loc="upper left")
    for lh in leg.legend_handles:
        lh.set_alpha(1)
    ax.grid(alpha=0.3)

    ax = axs[1]
    bins = np.arange(0, 14.5, 0.5)
    out = {"years": round(years, 2), "capture_width_ratios_assumed": CAPTURE_WIDTH_RATIOS, "regions": {}}
    for r, g in h.groupby("region"):
        e = g.groupby(pd.cut(g.hs, bins), observed=False).P_finite_kWm.sum()
        share_e = e / e.sum()
        share_t = g.groupby(pd.cut(g.hs, bins), observed=False).size() / len(g)
        ax.plot(bins[:-1] + 0.25, 100 * share_e, "o-", ms=3, label=f"{REGION_LABEL[r]}: energy")
        ax.plot(bins[:-1] + 0.25, 100 * share_t, ":", lw=1, color=ax.lines[-1].get_color())
        mean_p = g.P_finite_kWm.mean()
        e_year = mean_p * 8766 / 1000            # MWh per metre of crest per year
        q = np.cumsum(share_e.to_numpy())
        out["regions"][r] = {
            "mean_power_kWm": round(float(mean_p), 1),
            "energy_MWh_per_m_per_year": round(float(e_year), 0),
            "extracted_MWh_per_m_device_width_per_year": {str(c): round(float(c * e_year), 0) for c in CAPTURE_WIDTH_RATIOS},
            "share_of_time_hs_below_2m": round(float((g.hs < 2).mean()), 3),
            "share_of_energy_hs_below_2m": round(float(g.loc[g.hs < 2, "P_finite_kWm"].sum() / g.P_finite_kWm.sum()), 3),
            "hs_below_which_half_the_energy": float(bins[1:][np.searchsorted(q, 0.5)]),
        }
    ax.set(xlabel="significant wave height Hs [m] (0.5 m classes)", ylabel="share [%]", xlim=(0, 12),
           title="2. Where the energy comes from\n(solid: share of energy; dotted: share of time)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axs[2]
    regs = list(REGION_LABEL)
    x = np.arange(len(regs))
    e = [out["regions"][r]["energy_MWh_per_m_per_year"] for r in regs]
    ax.bar(x - 0.2, e, width=0.4, color="#1e78c8", label="theoretical (per m of wave crest)")
    lo = [out["regions"][r]["extracted_MWh_per_m_device_width_per_year"][str(CAPTURE_WIDTH_RATIOS[0])] for r in regs]
    mid = [out["regions"][r]["extracted_MWh_per_m_device_width_per_year"][str(CAPTURE_WIDTH_RATIOS[1])] for r in regs]
    hi = [out["regions"][r]["extracted_MWh_per_m_device_width_per_year"][str(CAPTURE_WIDTH_RATIOS[-1])] for r in regs]
    ax.bar(x + 0.2, mid, width=0.4, color="#7fb446", yerr=[np.subtract(mid, lo), np.subtract(hi, mid)], capsize=4,
           label=f"extracted, CWR {CAPTURE_WIDTH_RATIOS[1]:.0%} (bar: {CAPTURE_WIDTH_RATIOS[0]:.0%}-{CAPTURE_WIDTH_RATIOS[-1]:.0%})")
    for i, v in enumerate(e):
        ax.text(i - 0.2, v, f"{v:.0f}", ha="center", va="bottom", fontsize=9)
        ax.text(i + 0.2, hi[i], f"{mid[i]:.0f}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x, [REGION_LABEL[r] for r in regs])
    ax.set(ylabel="MWh per m per year", title="3. Yearly energy: theoretical vs extracted\n"
           "(CWR = capture width ratio, ASSUMED values)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.suptitle(f"From wave height to wave energy, NORA3 hourly {start:%Y}-{end:%Y} at the region centres", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIGURES / "wave_height_to_energy.png", dpi=130)
    (DATA_PROCESSED / "wave_height_to_energy.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
