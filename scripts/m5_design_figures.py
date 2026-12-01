"""Milestone 5 design study figures: one figure per candidate design plus an
overlay of all of them, and a CSV of every number.  Uses only the course
functions.  No design is chosen here.

Author : Anthony Parada
Class  : ECGR-3120, Section 1: Electromagnetic Fields and Waves, Dr. Soumitra R. Joy
Project: Magnetically Steered Cardiac Ablation
Date   : December 1, 2026

    python scripts/m5_design_figures.py
"""

import _bootstrap  # noqa: F401
from _bootstrap import FIGDIR

import csv
import numpy as np
import matplotlib.pyplot as plt

from emlab import conduction as cd
from emlab import steering as st
from emlab import thermal as th
from emlab import magnetostatics as ms
from emlab import plotting as P
from emlab.geometry import AblationSettings, Catheter, CoilPair, TipMagnet, seating_depth

CELLS = 12
LESION_BIAS = 0.945          # 12 cell lesion runs ~5.5 % low (Milestone 4 refinement)
MIN_LESION = 300.0           # mm^3, working minimum (not final)
B_BASE = float(ms.on_axis_pair_bz(np.array([0.0]), CoilPair())[0])
COMMANDS = np.radians(np.array([10.0, 20, 30, 40, 50, 60, 70, 75, 80]))

# tag, label, magnet length (m), remanence (T), field (T)
DESIGNS = [
    ("A", "minimum cost: 8 mm N42, 45 mT",  8e-3, 1.30, 0.045),
    ("B", "baseline: 4 mm N42, 80 mT",      4e-3, 1.30, 0.080),
    ("C", "field only: 4 mm N42, 160 mT",   4e-3, 1.30, 0.160),
    ("D", "magnet only: 8 mm N42, 80 mT",   8e-3, 1.30, 0.080),
    ("E", "6 mm N42, 100 mT",               6e-3, 1.30, 0.100),
    ("F", "8 mm N42, 100 mT",               8e-3, 1.30, 0.100),
    ("G", "8 mm N52, 100 mT",               8e-3, 1.45, 0.100),
]


def sweep(length, br, b):
    cat = Catheter(magnet=TipMagnet(length=length, remanence=br))
    rows = []
    for c in COMMANDS:
        reached = st.equilibrium_tilt(c, b, cat)
        err = c - reached
        depth = float(seating_depth(err))
        out = cd.solve(AblationSettings(depth=depth, cells_per_tip_radius=CELLS))
        rows.append({"cmd": np.degrees(c), "reached": np.degrees(reached),
                     "error": np.degrees(err), "depth": depth * 1e3,
                     "Z": out["impedance"], "tissue": out["fraction_myocardium"] * 100,
                     "lesion": out["lesion_volume"] * 1e9,
                     "lesion_corr": out["lesion_volume"] * 1e9 / LESION_BIAS})
    coil = CoilPair(current=CoilPair().current * b / B_BASE)
    cost = {"m": cat.magnet.moment_magnitude * 1e3,
            "beta": cat.magnet.moment_magnitude * b / cat.shaft_stiffness,
            "I": coil.current, "P": th.coil_dissipation(coil) / 1e3,
            "J": th.current_density(coil) / 1e6,
            "F": th.force_between_coils(coil, 240),
            "dT": th.temperature_rise(coil)}
    return rows, cost


def panels(axes, rows, color, label=None, marker="o-", **kw):
    x = [r["cmd"] for r in rows]
    for ax, key in zip(axes, ("reached", "depth", "lesion")):
        ax.plot(x, [r[key] for r in rows], marker, lw=2.0, color=color, label=label, **kw)


def dress(axes):
    lim = [0, 85]
    axes[0].plot(lim, lim, ls="--", lw=1.2, color=P.MUTED, label="ideal")
    axes[1].axhline(1.66, ls="--", lw=1.2, color=P.MUTED)
    axes[1].text(11, 1.69, "full stroke 1.66 mm", fontsize=8.5, color=P.MUTED)
    axes[2].axhline(MIN_LESION, ls="--", lw=1.2, color=P.MUTED)
    axes[2].text(11, MIN_LESION + 3, f"working minimum {MIN_LESION:.0f} mm$^3$",
                 fontsize=8.5, color=P.MUTED)
    P.style(axes[0], "commanded angle  (deg)", "achieved angle  (deg)", "(a)  aim")
    P.style(axes[1], "commanded angle  (deg)", "seating depth  (mm)", "(b)  contact")
    P.style(axes[2], "commanded angle  (deg)", "lesion volume, 12 cells  (mm$^3$)",
            "(c)  lesion")
    axes[1].set_ylim(0, 1.85)
    axes[2].set_ylim(240, 385)


results = {}
for tag, label, L, br, b in DESIGNS:
    rows, cost = sweep(L, br, b)
    results[tag] = (label, L, br, b, rows, cost)
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.1))
    panels(axes, rows, P.BLUE)
    dress(axes)
    fig.suptitle(f"Design {tag}  ({label})   m|B|/k = {cost['beta']:.2f}   "
                 f"{cost['P']:.2f} kW/coil   {cost['F']:.0f} N between coils",
                 fontsize=11, x=0.02, ha="left")
    P.save(fig, FIGDIR / f"m5_design_{tag}.png")
    r75 = next(r for r in rows if abs(r['cmd'] - 75.0) < 1e-9)
    print(f"{tag}: err75 {r75['error']:.1f} deg, depth {r75['depth']:.2f} mm, "
          f"lesion {r75['lesion']:.0f} ({r75['lesion_corr']:.0f} corr), {cost['P']:.2f} kW")

colors = ["#C9A227", P.MUTED, P.ORANGE, P.GREEN, P.BLUE, P.NAVY, "#B03A7A"]
fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.6))
style = {tag: col for tag, col in zip(results, colors)}
for tag in ["A", "B", "D", "E", "F", "G", "C"]:          # C last: it sits exactly on D
    label = results[tag][0]
    if tag == "C":
        panels(axes, results[tag][4], style[tag], label=f"{tag}  {label}  (same as D)",
               marker="s--", markerfacecolor="none", markersize=8, zorder=5)
    else:
        panels(axes, results[tag][4], style[tag], label=f"{tag}  {label}")
dress(axes)
axes[2].legend(frameon=False, fontsize=8, loc="lower left")
P.save(fig, FIGDIR / "m5_design_overlay.png")

with open(FIGDIR / "m5_design_study.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["design", "label", "magnet_length_mm", "Br_T", "B_mT", "m_mAm2", "beta",
                "I_A", "P_kW_per_coil", "J_A_per_mm2", "F_N", "dT_uncooled_K",
                "cmd_deg", "reached_deg", "error_deg", "depth_mm", "Z_ohm",
                "tissue_pct", "lesion_mm3", "lesion_corr_mm3"])
    for tag, (label, L, br, b, rows, c) in results.items():
        for r in rows:
            w.writerow([tag, label, L * 1e3, br, round(b * 1e3, 1), round(c["m"], 2),
                        round(c["beta"], 3), round(c["I"], 1), round(c["P"], 3),
                        round(c["J"], 3), round(c["F"], 0), round(c["dT"], 0),
                        round(r["cmd"], 1), round(r["reached"], 2), round(r["error"], 2),
                        round(r["depth"], 3), round(r["Z"], 2), round(r["tissue"], 1),
                        round(r["lesion"], 1), round(r["lesion_corr"], 1)])
print(f"  table  -> {FIGDIR / 'm5_design_study.csv'}")
