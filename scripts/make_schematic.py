"""Model schematic: two inputs -> two passive branches -> soma, with a voltage-gated shunt on the veto path.
Run:  python make_schematic.py      (writes fig_schematic.png at 300 dpi and fig_schematic.svg)"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch

plt.rcParams.update({"font.family": "DejaVu Sans", "svg.fonttype": "none"})
fig, ax = plt.subplots(figsize=(8.6, 4.6))
ax.set_xlim(0, 12.2); ax.set_ylim(0, 6.2); ax.axis("off")
EXC, VETO = "#1f3b73", "#c0392b"

def box(x, y, w, h, text, fc, fs=9, ec="k"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.12", fc=fc, ec=ec, lw=1.1))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs)

def arrow(p, q, color="k", ls="-", style="-|>", lw=1.3, rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=13, color=color, lw=lw, ls=ls,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))

# inputs
box(0.2, 4.55, 1.5, 0.9, "Input $x_1$\n(0 or 1)", "#f4f4f4")
box(0.2, 0.75, 1.5, 0.9, "Input $x_2$\n(0 or 1)", "#f4f4f4")
# branches
box(2.7, 4.35, 2.0, 1.3, "Branch 1\n(passive)\n$V_{d1}$", "#e3ebf8")
box(2.7, 0.55, 2.0, 1.3, "Branch 2\n(passive)\n$V_{d2}$", "#e3ebf8")
arrow((1.7, 5.0), (2.7, 5.0), EXC); ax.text(2.2, 5.18, "$g_{exc}$", ha="center", fontsize=8)
arrow((1.7, 1.2), (2.7, 1.2), EXC); ax.text(2.2, 1.38, "$g_{exc}$", ha="center", fontsize=8)
# soma
box(9.0, 2.3, 2.1, 1.6, "Soma $V_s$\nleaky integrate-\nand-fire", "#fbeedd")
arrow((11.1, 3.1), (12.1, 3.1), EXC); ax.text(11.6, 3.3, "spikes", ha="center", fontsize=8)
# excitatory path (solid)
arrow((4.7, 5.0), (9.0, 3.6), EXC, rad=-0.05); ax.text(7.0, 4.75, "$g_c$ (excitatory drive)", ha="center", fontsize=8, color=EXC)
arrow((4.7, 1.2), (9.0, 2.6), EXC, rad=0.05); ax.text(7.0, 1.45, "$g_c$ (excitatory drive)", ha="center", fontsize=8, color=EXC)
# veto path (dashed sensing, then flat-ended shunt)
ax.add_patch(Circle((5.15, 3.1), 0.32, fc="white", ec=VETO, lw=1.3)); ax.text(5.15, 3.1, "$\\Sigma$", ha="center", va="center", fontsize=12, color=VETO)
arrow((3.7, 4.35), (4.95, 3.36), VETO, "--"); arrow((3.7, 1.85), (4.95, 2.84), VETO, "--")
ax.text(3.35, 3.1, "$v_{sum}$ = summed\nbranch depolarisation", ha="center", va="center", fontsize=7.5, color=VETO)
arrow((5.47, 3.1), (5.95, 3.1), VETO)
box(5.95, 2.5, 2.2, 1.2, "Gate: sigmoid of $v_{sum}$\n(threshold and slope\nset by hand)", "#fbe4e0", fs=7.5, ec=VETO)
arrow((8.15, 3.1), (8.98, 3.1), VETO, style="-[", lw=2.0)   # flat bar = veto
ax.text(8.57, 2.72, "$g_{shunt}$", ha="center", fontsize=8, color=VETO)
ax.text(8.57, 3.38, "veto", ha="center", fontsize=8, color=VETO, style="italic")
# legend and note
ax.plot([0.3, 0.9], [0.2, 0.2], color=EXC, lw=1.3); ax.text(1.0, 0.2, "excitation", va="center", fontsize=8)
ax.plot([2.3, 2.9], [0.2, 0.2], color=VETO, lw=1.3, ls="--"); ax.text(3.0, 0.2, "voltage sensing", va="center", fontsize=8)
ax.plot([4.8, 5.4], [0.2, 0.2], color=VETO, lw=2.0); ax.text(5.5, 0.2, "shunt (veto) acting on the soma, $E_{shunt}=E_L$", va="center", fontsize=8)
fig.savefig("fig_schematic.png", dpi=300, bbox_inches="tight")
fig.savefig("fig_schematic.svg", bbox_inches="tight")
