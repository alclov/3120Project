"""Milestone 5 design study: which catheter/coil combination aims most accurately
within sensible limits.  Uses only the course functions (steering, conduction,
thermal, magnetostatics) and the provided dataclasses.

Author : Anthony Parada
Class  : ECGR-3120, Section 1: Electromagnetic Fields and Waves, Dr. Soumitra R. Joy
Project: Magnetically Steered Cardiac Ablation
Date   : December 1, 2026

    python scripts/m5_design_study.py
"""

import _bootstrap  # noqa: F401
from _bootstrap import FIGDIR

import numpy as np
import matplotlib.pyplot as plt

from emlab import conduction as cd
from emlab import steering as st
from emlab import thermal as th
from emlab import magnetostatics as ms
from emlab import plotting as P
from emlab.geometry import AblationSettings, Catheter, CoilPair, TipMagnet, seating_depth

CELLS = 12
LESION_BIAS = 0.945          # 12 cell lesion is ~5.5 % low (Milestone 4 refinement study)
STEEPEST = np.radians(75.0)  # steepest command the procedure needs
B_BASE = float(ms.on_axis_pair_bz(np.array([0.0]), CoilPair())[0])   # ~79.6 mT

# ----------------------------------------------------------- design limits
LIMITS = {
    "magnet radius (7 Fr shaft, 2.33 mm OD)": "<= 1.0 mm",
    "magnet length (keep rigid tip short)":    "<= 8 mm",
    "field (clinical systems 0.08 to 0.1 T)":   "<= 100 mT preferred",
    "current density (forced cooling)":         "<= 4 A/mm^2",
    "shaft stiffness":                          "fixed at 1.0 mN.m/rad",
    "insertion stroke":                         "fixed at 1.66 mm",
}

# name, magnet length (m), remanence (T), field (T)
DESIGNS = [
    ("A  minimum cost",         8e-3, 1.30, 0.045),
    ("B  baseline",             4e-3, 1.30, 0.080),
    ("C  field only",           4e-3, 1.30, 0.160),
    ("D  magnet only",          8e-3, 1.30, 0.080),
    ("E  6 mm magnet, 100 mT",  6e-3, 1.30, 0.100),
    ("F  8 mm magnet, 100 mT",  8e-3, 1.30, 0.100),
    ("G  8 mm N52, 100 mT",     8e-3, 1.45, 0.100),
]


def evaluate(length, br, b):
    cat = Catheter(magnet=TipMagnet(length=length, remanence=br))
    m = cat.magnet.moment_magnitude
    errs = {}
    for deg in (30, 60, 75):
        c = np.radians(deg)
        errs[deg] = np.degrees(c - st.equilibrium_tilt(c, b, cat))
    depth = float(seating_depth(np.radians(errs[75])))
    out = cd.solve(AblationSettings(depth=depth, cells_per_tip_radius=CELLS))
    coil = CoilPair(current=CoilPair().current * b / B_BASE)
    return {
        "m_mAm2": m * 1e3,
        "beta": m * b / cat.shaft_stiffness,
        "err30": errs[30], "err60": errs[60], "err75": errs[75],
        "depth": depth * 1e3,
        "Z": out["impedance"],
        "lesion": out["lesion_volume"] * 1e9,
        "lesion_corr": out["lesion_volume"] * 1e9 / LESION_BIAS,
        "I": coil.current,
        "P": th.coil_dissipation(coil) / 1e3,
        "J": th.current_density(coil) / 1e6,
        "F": th.force_between_coils(coil, 240),
    }


print(f"baseline coil centre field: {B_BASE*1e3:.1f} mT")
print("\nLimits applied:")
for k, v in LIMITS.items():
    print(f"  {k:42s} {v}")

rows = [(name, L, br, b, evaluate(L, br, b)) for name, L, br, b in DESIGNS]
hdr = ("design", "L mm", "Br T", "B mT", "m mAm2", "mB/k", "err30", "err60", "err75",
       "depth", "Z ohm", "lesion", "corr", "I A", "kW/coil", "A/mm2", "F N")
print("\n" + " | ".join(hdr))
for name, L, br, b, r in rows:
    print(f"{name:24s} {L*1e3:4.0f} {br:5.2f} {b*1e3:5.0f} {r['m_mAm2']:7.1f} {r['beta']:5.2f} "
          f"{r['err30']:6.1f} {r['err60']:6.1f} {r['err75']:6.1f} {r['depth']:5.2f} "
          f"{r['Z']:6.1f} {r['lesion']:6.0f} {r['lesion_corr']:6.0f} {r['I']:6.1f} "
          f"{r['P']:6.2f} {r['J']:5.2f} {r['F']:6.0f}")

# accuracy depends only on beta = m|B|/k: sweep it once
betas = np.linspace(0.2, 6.0, 80)
err_curve = []
for beta in betas:
    cat = Catheter()
    b = beta * cat.shaft_stiffness / cat.magnet.moment_magnitude
    err_curve.append(np.degrees(STEEPEST - st.equilibrium_tilt(STEEPEST, b, cat)))
err_curve = np.array(err_curve)

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
axes[0].plot(betas, err_curve, lw=2.2, color=P.BLUE)
for (name, L, br, b, r), col in zip(rows, P.SERIES * 3):
    axes[0].plot(r["beta"], r["err75"], "o", color=P.NAVY)
    axes[0].annotate(name.split()[0], (r["beta"], r["err75"]), textcoords="offset points",
                     xytext=(6, -14 if name.startswith("D") else 4), fontsize=9)
P.style(axes[0], "steering ratio  m|B| / k", "aiming error at 75$^\\circ$ command  (deg)",
        "(a)  accuracy depends only on m|B|/k")
for name, L, br, b, r in rows:
    axes[1].plot(r["P"], r["err75"], "o", color=P.NAVY)
    axes[1].annotate(name.split()[0], (r["P"], r["err75"]), textcoords="offset points",
                     xytext=(6, 4), fontsize=9)
P.style(axes[1], "coil dissipation per coil  (kW)", "aiming error at 75$^\\circ$  (deg)",
        "(b)  what each design costs")
P.save(fig, FIGDIR / "m5_design_study.png")
