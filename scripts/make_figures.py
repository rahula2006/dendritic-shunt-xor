"""make_figures.py -- regenerate ALL main (Fig. 1-14) and Supplementary (Fig. S1-S6) figures from data, to JCNS specifications.
Every figure is drawn from the result CSVs (or the model, for voltage traces); no image is stitched, resized or combined.
Outputs per figure (directory OUT): FigN.eps (vector, fonts embedded), FigN.tif (600 dpi, LZW), FigN_600.png (for Word).
Run from any folder:  python make_figures.py <repo_dir> <out_dir>

Produces: Fig. 1 to 14 of the article and Fig. S1 to S6 of Online Resource 1 (EPS, TIFF, 600-dpi PNG)
Inputs:   see the script
Outputs:  see the script
Run:      python scripts/make_figures.py [repo_dir] [output_dir]   (defaults: repository root, figures/)
"""
import os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]   # repository root
sys.path.insert(0, str(ROOT / 'src'))
os.chdir(ROOT)                               # relative paths (data/, results/) resolve from the repository root
import json, itertools
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch, Rectangle
from matplotlib.text import Text
from scipy.stats import beta

REPO = sys.argv[1] if len(sys.argv) > 1 else str(ROOT)
OUT = sys.argv[2] if len(sys.argv) > 2 else str(ROOT / 'figures')
os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, REPO)
import dendritic_xor_model as m
RES = os.path.join(REPO, 'results')
MM = 1 / 25.4; W1, W2 = 84 * MM, 174 * MM            # JCNS single and double column widths
FONT = 'Liberation Sans'                              # metric-compatible with Arial
plt.rcParams.update({
    'font.family': FONT, 'font.size': 8, 'axes.labelsize': 8, 'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 8,
    'axes.linewidth': 0.7, 'lines.linewidth': 1.2, 'xtick.major.width': 0.7, 'ytick.major.width': 0.7, 'xtick.major.size': 3, 'ytick.major.size': 3,
    'axes.spines.top': False, 'axes.spines.right': False, 'ps.fonttype': 42, 'pdf.fonttype': 42,
    'mathtext.fontset': 'custom', 'mathtext.rm': FONT, 'mathtext.it': FONT + ':italic', 'mathtext.bf': FONT + ':bold', 'mathtext.default': 'it',
    'savefig.dpi': 600, 'figure.dpi': 100})
BLUE, ORANGE, GREEN, VERM, SKY, PURPLE, GREY = '#0072B2', '#E69F00', '#009E73', '#D55E00', '#56B4E9', '#CC79A7', '#999999'
LETTERS = {}          # figure -> panel letters used
G = r'$g_{\mathrm{%s}}$'
def gl(s): return G % s
LAB_GSM, LAB_GC, LAB_GE = gl('shunt,max') + ' (× leak)', r'$g_{c}$ (× leak)', gl('exc') + ' (× leak)'

def R(name): return pd.read_csv(os.path.join(RES, name))
def cp(k, n):
    k = int(round(k)); lo = 0.0 if k == 0 else beta.ppf(.025, k, n - k + 1); hi = 1.0 if k == n else beta.ppf(.975, k + 1, n - k); return lo, hi
def letter(ax, ch, name, dx=-0.20, dy=1.04):
    ax.text(dx, dy, ch, transform=ax.transAxes, fontsize=10, fontweight='bold', va='bottom', ha='left'); LETTERS.setdefault(name, []).append(ch)
def save(fig, name):
    fig.savefig(f'{OUT}/{name}.eps'); fig.savefig(f'{OUT}/{name}.tif', dpi=600, pil_kwargs={'compression': 'tiff_lzw', 'dpi': (600, 600)})
    fig.savefig(f'{OUT}/{name}_600.png', dpi=600)
    CHECK[name] = check(fig, name); plt.close(fig)
CHECK = {}
def check(fig, name):
    fig.canvas.draw(); r = fig.canvas.get_renderer()
    skip = set()
    for ax_ in fig.axes:
        for axis in (ax_.xaxis, ax_.yaxis):
            lo, hi = sorted(axis.get_view_interval()); tol = 1e-6 * (hi - lo)
            for tk in axis.get_major_ticks():
                if tk.get_loc() < lo - tol or tk.get_loc() > hi + tol: skip.update([tk.label1, tk.label2])   # tick labels outside the view are not drawn
    texts = [t for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip() and t not in skip]
    sizes = [t.get_fontsize() for t in texts]
    bbs = [(t, t.get_window_extent(r)) for t in texts]
    ov = 0; pairs = []
    for (a, ba), (b, bb) in itertools.combinations(bbs, 2):
        if ba.width == 0 or bb.width == 0: continue
        if ba.overlaps(bb):
            ix = min(ba.x1, bb.x1) - max(ba.x0, bb.x0); iy = min(ba.y1, bb.y1) - max(ba.y0, bb.y0)
            if ix > 1.0 and iy > 1.0: ov += 1; pairs.append((a.get_text()[:18], b.get_text()[:18]))
    titles = sum(1 for ax in fig.axes if ax.get_title() or ax.get_title('left') or ax.get_title('right'))
    w, h = fig.get_size_inches() * 25.4
    return dict(width_mm=round(w, 1), height_mm=round(h, 1), font=FONT, font_min=min(sizes), font_max=max(sizes), embedded_titles=titles, text_overlaps=ov, overlap_pairs=pairs[:4])

def style_phase(ax, df, xcol, ycol, star, xlim, ylim, labels=None):
    cls = {'XOR': 0, 'AND': 1, 'OR': 2, 'other': 3}; col = [BLUE, VERM, PURPLE, '#D9D9D9']
    xs, ys = np.sort(df[xcol].unique()), np.sort(df[ycol].unique())
    Z = np.full((len(ys), len(xs)), 3)
    for r in df.itertuples():
        Z[np.searchsorted(ys, getattr(r, ycol)), np.searchsorted(xs, getattr(r, xcol))] = cls[r.function]
    dx, dy = (xs[1] - xs[0]) / 2, (ys[1] - ys[0]) / 2
    from matplotlib.colors import ListedColormap
    ax.imshow(Z, origin='lower', aspect='auto', cmap=ListedColormap(col), vmin=0, vmax=3, interpolation='nearest',
              extent=[xs[0] - dx, xs[-1] + dx, ys[0] - dy, ys[-1] + dy])
    ax.set_xlim(*xlim); ax.set_ylim(*ylim)
    for k, nm in enumerate(['XOR', 'AND', 'OR', 'other']):
        yy, xx = np.where(Z == k)
        if len(xx) and nm != 'AND':
            ax.text(xs[0] + (xs[-1] - xs[0]) * xx.mean() / max(Z.shape[1] - 1, 1), ys[0] + (ys[-1] - ys[0]) * yy.mean() / max(Z.shape[0] - 1, 1), nm,
                    ha='center', va='center', fontweight='bold', color='white' if nm == 'XOR' else 'black')
    ax.plot(*star, marker='*', ms=9, mfc='white', mec='black', mew=0.8, ls='none')
    return Z, xs, ys

# =============================================================================================== Fig. 1 schematic
def fig1():
    fig, ax = plt.subplots(figsize=(W2, 3.45)); ax.set_xlim(0, 13.2); ax.set_ylim(0, 6.6); ax.axis('off')
    EXC, VETO = BLUE, VERM
    def box(x, y, w, h, t, fc, ec='black'):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.04,rounding_size=0.12', fc=fc, ec=ec, lw=1)); ax.text(x + w / 2, y + h / 2, t, ha='center', va='center')
    def arr(p, q, c='black', ls='-', st='-|>', lw=1.2, rad=0.0):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle=st, mutation_scale=11, color=c, lw=lw, ls=ls, connectionstyle=f'arc3,rad={rad}', shrinkA=0, shrinkB=0))
    box(0.1, 4.9, 1.7, 0.95, 'Input $x_1$\n(0 or 1)', '#F2F2F2'); box(0.1, 0.8, 1.7, 0.95, 'Input $x_2$\n(0 or 1)', '#F2F2F2')
    box(3.0, 4.6, 2.0, 1.4, 'Branch 1\n(passive)\n$V_{d1}$', '#DCE8F5'); box(3.0, 0.6, 2.0, 1.4, 'Branch 2\n(passive)\n$V_{d2}$', '#DCE8F5')
    arr((1.8, 5.35), (3.0, 5.35), EXC); ax.text(2.4, 5.55, gl('exc'), ha='center'); arr((1.8, 1.27), (3.0, 1.27), EXC); ax.text(2.4, 1.47, gl('exc'), ha='center')
    box(10.4, 2.4, 2.5, 1.8, 'Soma $V_s$\nleaky integrate-\nand-fire', '#FCEFD9'); arr((12.9, 3.3), (13.2, 3.3), EXC)
    ax.text(12.6, 4.45, 'spikes', ha='center')
    arr((5.0, 5.4), (10.4, 3.95), EXC, rad=-0.06); ax.text(7.9, 5.35, r'$g_{c}$ (excitatory drive)', ha='center', color=EXC)
    arr((5.0, 1.3), (10.4, 2.65), EXC, rad=0.06); ax.text(7.9, 1.2, r'$g_{c}$ (excitatory drive)', ha='center', color=EXC)
    ax.add_patch(Circle((5.9, 3.3), 0.36, fc='white', ec=VETO, lw=1.3)); ax.text(5.9, 3.3, r'$\Sigma$', ha='center', va='center', color=VETO, fontsize=12)
    arr((4.0, 4.6), (5.7, 3.58), VETO, '--'); arr((4.0, 2.0), (5.7, 3.02), VETO, '--')
    ax.text(3.95, 3.3, '$v_{sum}$: summed\nbranch\ndepolarisation', ha='center', va='center', color=VETO)
    arr((6.26, 3.3), (6.9, 3.3), VETO)
    box(6.9, 2.55, 2.5, 1.5, 'Gate: sigmoid\nof $v_{sum}$ (threshold\nand slope set by hand)', '#FBE3DF', VETO)
    arr((9.4, 3.3), (10.38, 3.3), VETO, st='-[', lw=2.2); ax.text(9.9, 2.85, '$g_{shunt}$', ha='center', va='top', color=VETO); ax.text(9.9, 3.75, 'veto', ha='center', color=VETO, style='italic')
    ax.plot([0.2, 0.9], [0.1, 0.1], color=EXC, lw=1.3); ax.text(1.0, 0.1, 'excitation', va='center')
    ax.plot([3.3, 4.0], [0.1, 0.1], color=VETO, lw=1.3, ls='--'); ax.text(4.1, 0.1, 'voltage sensing', va='center')
    ax.plot([6.9, 7.6], [0.1, 0.1], color=VETO, lw=2.2); ax.text(7.7, 0.1, r'shunt acting on the soma, $E_{shunt}=E_L$', va='center')
    fig.subplots_adjust(0.01, 0.01, 0.99, 0.99); save(fig, 'Fig1')

# =============================================================================================== trace grids
def trace_grid(p, name, T=None):
    fig, axes = plt.subplots(4, 4, figsize=(W2, 6.3), sharex=True, sharey='row')
    for j, (x1, x2) in enumerate(m.PATTERNS):
        r = m.simulate(x1, x2, p, record=True); vs = (r['Vd1'] - p.E_L) + (r['Vd2'] - p.E_L)
        axes[0, j].plot(r['t'], r['Vd1'], color=BLUE, label=r'$V_{d1}$'); axes[0, j].plot(r['t'], r['Vd2'], color=ORANGE, ls='--', label=r'$V_{d2}$')
        axes[1, j].plot(r['t'], vs, color='black'); axes[1, j].axhline(p.v_shunt_th - p.E_L, color=VERM, ls=':', lw=1.3)
        axes[2, j].plot(r['t'], r['g_shunt'], color=PURPLE)
        axes[3, j].plot(r['t'], r['Vs'], color=GREEN); axes[3, j].axhline(p.V_th, color='black', ls='--', lw=0.9)
        axes[0, j].text(0.5, 1.04, f'({x1}, {x2})', transform=axes[0, j].transAxes, fontweight='bold', ha='center', va='bottom')
        axes[3, j].set_xlabel('Time (ms)')
    for i, l in enumerate(['Branch voltage (mV)', r'$v_{\mathrm{sum}}$ (mV above rest)', gl('shunt') + ' (× leak)', 'Soma voltage (mV)']):
        axes[i, 0].set_ylabel(l); letter(axes[i, 0], 'abcd'[i], name, dx=-0.62 if i != 1 else -0.62, dy=0.92)
    for j in range(4): axes[2, j].set_ylim(bottom=-0.04 * axes[2, :].flat[0].get_ylim()[1] if False else None)
    axes[0, 0].legend(loc='center left', bbox_to_anchor=(0.0, 0.55), frameon=False)
    fig.subplots_adjust(left=0.17, right=0.99, top=0.95, bottom=0.07, wspace=0.12, hspace=0.18); save(fig, name)
def fig2(): trace_grid(m.Params(), 'Fig2')
def fig13():
    a = pd.read_csv(os.path.join(REPO, 'data', 'allen_human_ephys_features.csv'))
    E, t, V = a.vrest.median(), a.tau.median(), a.threshold_v_long_square.median()
    trace_grid(m.allen_params(E, t, V, g_exc=15.0, g_c=12.0, g_shunt_max=60.0, v_shunt_th=m.derived_v_shunt_th(15.0, E), T=200.0), 'Fig13')

# =============================================================================================== Fig. 3 architecture controls
def fig3():
    cats = [('structural', 'soma', 'Two-branch, somatic shunt'), ('structural', 'dendrite', 'Two-branch, dendritic shunt'), ('lumped', 'soma', 'Lumped, somatic shunt'),
            ('lumped', 'dendrite', 'Lumped, dendritic shunt'), ('product', 'soma', 'Explicit product'), ('noshunt', 'soma', 'No shunt')]
    d = R('architecture_control_results.csv'); c = R('post_correction_architecture_controls.csv')
    fig, axes = plt.subplots(1, 2, figsize=(W2, 2.75), sharey=True)
    for ax, df, n, ttl in [(axes[0], d, 4000, 'a'), (axes[1], c, 400, 'b')]:
        for i, (a_, s_, lab) in enumerate(cats):
            row = df[(df.arch == a_) & (df.shunt_site == s_)]
            if len(row) == 0: ax.text(2, i, 'not run', va='center', style='italic'); continue
            r = row.iloc[0]; k = r.xor if 'xor' in r else r.frac_XOR * n; rate = k / n * 100; lo, hi = cp(k, n)
            ax.barh(i, rate, color=BLUE, height=0.62, xerr=[[rate - lo * 100], [hi * 100 - rate]], error_kw=dict(lw=1, capsize=2))
            ax.text(max(hi * 100, rate) + 1.5, i, f'{rate:.1f}%', va='center')
        ax.set_xlim(0, 82); ax.set_yticks(range(len(cats))); ax.set_yticklabels([c_[2] for c_ in cats] if ax is axes[0] else []); ax.invert_yaxis()
        ax.set_xlabel('Parameter draws giving XOR (%)'); letter(ax, ttl, 'Fig3', dx=-0.62 if ax is axes[0] else -0.08)
    fig.subplots_adjust(left=0.27, right=0.985, top=0.93, bottom=0.17, wspace=0.12); save(fig, 'Fig3')

# =============================================================================================== Fig. 4 and 14 phase diagrams
def fig4():
    fig, axes = plt.subplots(1, 2, figsize=(W2, 2.85), sharey=True)
    for ax, f, ch in [(axes[0], 'parameter_sweep_results.csv', 'a'), (axes[1], 'parameter_sweep_fine_results.csv', 'b')]:
        style_phase(ax, R(f), 'g_shunt_max', 'g_c', (40, 3.7), (0, 50), (1, 6)); ax.set_xlabel(LAB_GSM); letter(ax, ch, 'Fig4', dx=-0.2 if ch == 'a' else -0.08)
        ax.annotate('AND', xy=(2.2, 1.5), xytext=(10, 1.25), arrowprops=dict(arrowstyle='-|>', lw=1), va='center', fontweight='bold')
    axes[0].set_ylabel(LAB_GC); fig.subplots_adjust(left=0.085, right=0.99, top=0.93, bottom=0.17, wspace=0.1); save(fig, 'Fig4')
def fig14():
    fig, ax = plt.subplots(figsize=(W1, 2.9)); style_phase(ax, R('post_correction_sweep.csv'), 'g_shunt_max', 'g_c', (60, 12), (-3, 153), (2, 31))
    ax.set_xlabel(LAB_GSM); ax.set_ylabel(LAB_GC); fig.subplots_adjust(left=0.2, right=0.98, top=0.98, bottom=0.18); save(fig, 'Fig14')

# =============================================================================================== Fig. 5 coincidence / jitter
def fig5():
    cw, oj = R('coincidence_window.csv'), R('input_onset_jitter_equal_conditions.csv')
    names = {c: n for c, n in zip(sorted(cw.config.unique()), ['Default', 'Gradual-rule solution', 'One-shot target'])}
    # order by content
    names = {}
    for c in cw.config.unique():
        names[c] = 'Default' if c.startswith('default') else ('Gradual-rule solution' if c.startswith('gradual') else 'One-shot target')
    sty = {'Default': (BLUE, 'o', '-', 6.5, True), 'Gradual-rule solution': (ORANGE, 's', '--', 4.5, False), 'One-shot target': (GREEN, '^', ':', 2.8, False)}
    fig, ax = plt.subplots(1, 2, figsize=(W2, 2.95))
    for c in cw.config.unique():
        g = cw[cw.config == c].sort_values('delay_ms'); col, mk, ls, ms, fill = sty[names[c]]
        ax[0].plot(g.delay_ms, g.spikes_for_11, color=col, marker=mk, ms=ms, ls=ls, mfc=col if fill else 'white', label=names[c])
    ax[0].set_xlabel('Onset delay between inputs (ms)'); ax[0].set_ylabel('Spikes in the (1, 1) pattern'); ax[0].set_yticks([0, 1, 2]); ax[0].set_ylim(-0.1, 2.15)
    def draw_b(a, zoom=False):
        for k, c in enumerate(oj.config.unique()):
            g = oj[oj.config == c].sort_values('onset_sd_ms'); col, mk, ls, ms, fill = sty[names[c]]; dx = (k - 1) * 0.09
            a.errorbar(g.onset_sd_ms + dx, g.rate * 100, yerr=[(g.rate - g.cp_lo) * 100, (g.cp_hi - g.rate) * 100], color=col, marker=mk, ms=ms * 0.7, ls=ls, capsize=2, mfc=col if fill else 'white', lw=1)
    draw_b(ax[1]); ax[1].set_ylim(0, 105); ax[1].set_xlim(-0.4, 5.6); ax[1].set_xlabel('Input onset jitter SD (ms)'); ax[1].set_ylabel('All four patterns correct (%)')
    ins = ax[1].inset_axes([0.42, 0.14, 0.55, 0.42]); draw_b(ins, True); ins.set_ylim(88, 101); ins.set_xlim(-0.4, 5.6); ins.tick_params(labelsize=8)
    ax[1].add_patch(Rectangle((-0.4, 88), 6.0, 13, fill=False, ec=GREY, ls='--', lw=0.8))
    h = [plt.Line2D([], [], color=sty[n][0], marker=sty[n][1], ls=sty[n][2], mfc=sty[n][0] if sty[n][4] else 'white', ms=5) for n in sty]
    fig.legend(h, list(sty), loc='upper center', ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.02))
    for a_, ch, dx in [(ax[0], 'a', -0.2), (ax[1], 'b', -0.2)]: letter(a_, ch, 'Fig5', dx=dx, dy=1.02)
    fig.subplots_adjust(left=0.085, right=0.99, top=0.88, bottom=0.17, wspace=0.28); save(fig, 'Fig5')

# =============================================================================================== Fig. 6 kernel
def fig6():
    mk, sk = R('timing_kernel_mapping.csv'), R('success_vs_update_fraction_k.csv')
    fig, ax = plt.subplots(1, 3, figsize=(W2, 2.6)); dt = np.linspace(-3, 6, 500)
    K = np.where(dt <= 0, np.exp(dt / 0.5), np.exp(-dt / 3.0)); ax[0].plot(dt, K, color=BLUE)
    ax[0].set_xlabel(r'$\Delta t$ (kernel units)'); ax[0].set_ylabel(r'Kernel $K(\Delta t)$'); ax[0].set_ylim(0, 1.05)
    ax[1].errorbar(mk.sigma, mk.mean_k, yerr=mk.sd_k, color=BLUE, marker='o', ms=3.5, capsize=2); ax[1].set_xlabel(r'Jitter SD $\sigma$ (kernel units)'); ax[1].set_ylabel(r'Update fraction $k$'); ax[1].set_ylim(0, 1.05)
    ax[2].errorbar(sk.k, sk.rate * 100, yerr=[(sk.rate - sk.cp_lo) * 100, (sk.cp_hi - sk.rate) * 100], color=BLUE, marker='o', ms=3.5, capsize=2)
    ax[2].set_xlabel(r'Update fraction $k$'); ax[2].set_ylabel('Initial conditions reaching XOR (%)'); ax[2].set_ylim(0, 105)
    for a_, ch in zip(ax, 'abc'): letter(a_, ch, 'Fig6', dx=-0.27, dy=1.03)
    fig.subplots_adjust(left=0.075, right=0.99, top=0.92, bottom=0.2, wspace=0.42); save(fig, 'Fig6')

# =============================================================================================== Fig. 7 before / after
def fig7():
    rows = [('Illustrative start', m.Params(g_exc=1.25, g_shunt_max=5.0)), ('Gradual rule, end state', m.Params(g_exc=1.6, g_shunt_max=50.0)), ('One-shot target', m.Params(g_exc=1.2873, g_shunt_max=35.2))]
    fig, axes = plt.subplots(3, 4, figsize=(W2, 4.6), sharex=True, sharey=True)
    for i, (lab, p) in enumerate(rows):
        for j, (x1, x2) in enumerate(m.PATTERNS):
            r = m.simulate(x1, x2, p, record=True); a = axes[i, j]; a.plot(r['t'], r['Vs'], color=GREEN, lw=1.0); a.axhline(p.V_th, color='black', ls='--', lw=0.9)
            if i == 0: a.text(0.5, 1.04, f'({x1}, {x2})', transform=a.transAxes, fontweight='bold', ha='center', va='bottom')
            if i == 2: a.set_xlabel('Time (ms)')
        axes[i, 0].set_ylabel(lab + '\nSoma voltage (mV)'); letter(axes[i, 0], 'abc'[i], 'Fig7', dx=-0.72, dy=0.9)
    fig.subplots_adjust(left=0.2, right=0.99, top=0.94, bottom=0.09, wspace=0.1, hspace=0.12); save(fig, 'Fig7')

# =============================================================================================== Fig. 8 jitter
def fig8():
    j, md = R('jitter_results.csv'), R('jitter_margin_dependence.csv')
    fig, ax = plt.subplots(1, 2, figsize=(W2, 2.75), sharey=True)
    ax[0].errorbar(j.sigma, j.rate * 100, yerr=[(j.rate - j.cp_lo) * 100, (j.cp_hi - j.rate) * 100], color=BLUE, marker='o', ms=3.5, capsize=2)
    sty = {1.1: (VERM, '^', ':'), 1.6: (ORANGE, 's', '--'), 2.5: (GREEN, 'o', '-')}
    for gm, g in md.groupby('gs_margin'):
        k = (g.rate * g.n).round(); lo = np.array([cp(a, int(b))[0] for a, b in zip(k, g.n)]); hi = np.array([cp(a, int(b))[1] for a, b in zip(k, g.n)])
        c, mk, ls = sty[gm]; ax[1].errorbar(g.sigma, g.rate * 100, yerr=[g.rate * 100 - lo * 100, hi * 100 - g.rate * 100], color=c, marker=mk, ls=ls, ms=4, capsize=2, label=f'Target margin {gm}')
    for a_ in ax: a_.set_xlabel(r'Timing jitter SD $\sigma$ (kernel units)'); a_.set_ylim(0, 105)
    ax[0].set_ylabel('One-shot XOR success (%)'); ax[1].legend(loc='upper right', frameon=False)
    letter(ax[0], 'a', 'Fig8', dx=-0.2); letter(ax[1], 'b', 'Fig8', dx=-0.08)
    fig.subplots_adjust(left=0.085, right=0.99, top=0.89, bottom=0.18, wspace=0.08); save(fig, 'Fig8')

# =============================================================================================== Fig. 9 capture volume
def fig9():
    C = R('capture_volume_results.csv')
    rules = [('no learning (prior XOR volume)', 'No learning', '#BBBBBB', ''), ('BTSP-style one-shot sigma=0.0', r'One-shot, $\sigma = 0$', BLUE, ''), ('BTSP-style one-shot sigma=1.0', r'One-shot, $\sigma = 1$', SKY, '///'),
             ('gradual error-driven (orig bounds)', 'Gradual, original bounds', VERM, ''), ('gradual error-driven (wide bounds)', 'Gradual, wide bounds', ORANGE, '///')]
    boxes = [('A_original', 'Original box'), ('B_moderate', 'Moderate box'), ('C_wide', 'Wide box')]
    fig, ax = plt.subplots(figsize=(W2, 3.2)); w = 0.16
    for k, (rule, lab, col, hatch) in enumerate(rules):
        for i, (b, bl) in enumerate(boxes):
            r = C[(C.box == b) & (C.rule == rule)]
            if r.empty: continue
            r = r.iloc[0]; x = i + (k - 2) * w; ax.bar(x, r.rate * 100, w * 0.92, color=col, hatch=hatch, edgecolor='black', lw=0.5, label=lab if i == 0 else None,
                                                       yerr=[[r.rate * 100 - r.cp_lo * 100], [r.cp_hi * 100 - r.rate * 100]], error_kw=dict(lw=0.9, capsize=1.5))
            if r.rate == 0: ax.text(x, 2.5, '0', ha='center')
    ax.set_xticks(range(3)); ax.set_xticklabels([b[1] for b in boxes]); ax.set_ylim(0, 108); ax.set_ylabel('Runs reaching XOR (%)')
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=5, frameon=False, handlelength=1.3, columnspacing=1.0)
    fig.subplots_adjust(left=0.075, right=0.995, top=0.88, bottom=0.1); save(fig, 'Fig9')

# =============================================================================================== Fig. 10 Allen distributions
def fig10():
    a = pd.read_csv(os.path.join(REPO, 'data', 'allen_human_ephys_features.csv'))
    cols = [('vrest', 'Resting potential (mV)', -65.0), ('tau', 'Membrane time constant (ms)', 10.0), ('threshold_v_long_square', 'Spike threshold (mV)', -50.0)]
    fig, ax = plt.subplots(1, 3, figsize=(W2, 2.5))
    for k, (c, l, mv) in enumerate(cols):
        ax[k].hist(a[c], bins=30, color=SKY, edgecolor='white', lw=0.3); ax[k].axvline(mv, color=VERM, lw=1.6); ax[k].axvline(a[c].median(), color='black', ls='--', lw=1.3)
        ax[k].set_xlabel(l); letter(ax[k], 'abc'[k], 'Fig10', dx=-0.2 if k == 0 else -0.14, dy=1.03)
    ax[0].set_ylabel('Neurons')
    fig.legend([plt.Line2D([], [], color=VERM, lw=1.6), plt.Line2D([], [], color='black', ls='--', lw=1.3)], ['Default model value', 'Allen median'], loc='upper center', ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.03))
    fig.subplots_adjust(left=0.075, right=0.99, top=0.84, bottom=0.2, wspace=0.28); save(fig, 'Fig10')

# =============================================================================================== Fig. 11 per neuron
def fig11():
    n = R('corrected_model_results.csv'); d = n[n.rule == 'derived_th']; t = R('per_neuron_tuned_search.csv')
    fig, ax = plt.subplots(2, 2, figsize=(W2, 5.2)); xs = np.linspace(-58, -22, 20)
    a = ax[0, 0]; nx = d[d.xor == 0]; yx = d[d.xor == 1]
    a.plot(nx.V_th, nx.E_L, 'o', ms=3, color=GREY, label='Not XOR'); a.plot(yx.V_th, yx.E_L, '^', ms=4, color=VERM, label='XOR'); a.plot(xs, 2 * xs, 'k--', lw=1.1, label=r'$V_{\mathrm{th}}=E_L/2$')
    b = ax[0, 1]; bins = np.linspace(d.V_th.min(), d.V_th.max(), 21)
    b.hist([yx.V_th, nx.V_th], bins=bins, stacked=True, color=[VERM, GREY], edgecolor='white', lw=0.3, label=['XOR', 'Not XOR'])
    c = ax[1, 0]; f = t[t.found == 1]; nf = t[(t.found == 0) & (t.ceiling_blocked == 0)]; ab = t[t.ceiling_blocked == 1]
    c.plot(nf.V_th, nf.E_L, 'o', ms=3, color=SKY, label='Not found'); c.plot(f.V_th, f.E_L, '^', ms=4, color=VERM, label='XOR found'); c.plot(ab.V_th, ab.E_L, 'x', ms=4, color='black', label='Above ceiling')
    c.plot(xs, 2 * xs, 'k--', lw=1.1)
    dd = ax[1, 1]; dd.plot(f.margin_fire_mV, f.margin_silent_mV, 'o', ms=3, color=BLUE)
    for a_ in (a, c): a_.set_xlabel(r'Spike threshold $V_{\mathrm{th}}$ (mV)'); a_.set_ylabel(r'Resting potential $E_L$ (mV)'); a_.set_xlim(-58, -22); a_.set_ylim(-90, -52)
    b.set_xlabel(r'Spike threshold $V_{\mathrm{th}}$ (mV)'); b.set_ylabel('Neurons'); dd.set_xlabel('Firing margin (mV)'); dd.set_ylabel('Silencing margin (mV)'); dd.set_xlim(left=-0.3); dd.set_ylim(bottom=-0.3)
    for a_, ch in zip((a, b, c, dd), 'abcd'): letter(a_, ch, 'Fig11', dx=-0.2, dy=1.17 if a_ is not dd else 1.03)
    for a_, nc in ((a, 3), (b, 2), (c, 3)): a_.legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=nc, frameon=False, handlelength=1.4, columnspacing=1.0)
    fig.subplots_adjust(left=0.095, right=0.99, top=0.9, bottom=0.085, wspace=0.28, hspace=0.45); save(fig, 'Fig11')

# =============================================================================================== Fig. 12 caps
def fig12():
    e = R('E1_cap_summary.csv'); fig, ax = plt.subplots(figsize=(W1, 2.9))
    ax.errorbar(e.cap_x_leak, e.fraction * 100, yerr=[(e.fraction - e.cp_lo) * 100, (e.cp_hi - e.fraction) * 100], color=BLUE, marker='o', ms=4, capsize=2)
    ax.set_xscale('log'); ax.set_xticks([1, 2, 5, 10, 20, 48]); ax.set_xticklabels(['1', '2', '5', '10', '20', '48']); ax.set_ylim(0, 100)
    ax.set_xlabel(r'Cap on $g_{\mathrm{exc}}$ and $g_{c}$ (× leak)'); ax.set_ylabel('Neurons computing XOR (%)'); fig.subplots_adjust(left=0.2, right=0.97, top=0.97, bottom=0.2); save(fig, 'Fig12')

# =============================================================================================== SI figures
PAR = {'g_exc': gl('exc'), 'g_shunt_max': gl('shunt,max'), 'g_c': r'$g_{c}$', 'v_shunt_th': r'$v_{\mathrm{shunt,th}}$', 'v_shunt_slope': r'slope', 'E_L': r'$E_L$', 'V_th': r'$V_{\mathrm{th}}$', 'tau': r'$\tau$'}
def figS1():
    s = R('E4_sobol_indices.csv'); fig, ax = plt.subplots(1, 2, figsize=(W2, 2.9), sharey=True)
    for a_, o, ch in [(ax[0], 'margin_score', 'a'), (ax[1], 'xor_indicator', 'b')]:
        g = s[s.output == o].reset_index(drop=True); x = np.arange(len(g))
        a_.bar(x - 0.2, g.S1, 0.38, yerr=[g.S1 - g.S1_lo, g.S1_hi - g.S1], color=SKY, edgecolor='black', lw=0.4, error_kw=dict(lw=0.8, capsize=1.5), label='First order')
        a_.bar(x + 0.2, g.ST, 0.38, yerr=[g.ST - g.ST_lo, g.ST_hi - g.ST], color=BLUE, edgecolor='black', lw=0.4, hatch='///', error_kw=dict(lw=0.8, capsize=1.5), label='Total order')
        a_.set_xticks(x); a_.set_xticklabels([PAR[p] for p in g.param], rotation=45, ha='right'); a_.axhline(0, color='black', lw=0.6); letter(a_, ch, 'FigS1', dx=-0.2 if ch == 'a' else -0.08)
    ax[0].set_ylabel('Sobol index'); ax[0].set_ylim(-0.15, 1.0)
    h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, loc='upper center', ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.subplots_adjust(left=0.085, right=0.99, top=0.88, bottom=0.25, wspace=0.08); save(fig, 'FigS1')
def figS2():
    nz = R('E7_noisy_input.csv'); fig, ax = plt.subplots(1, 2, figsize=(W2, 2.9))
    sty = {'default': ('Default', BLUE, 'o', '-'), 'gradual final (1.6,50)': ('Gradual-rule solution', ORANGE, 's', '--'), 'BTSP target (1.2873,35.2)': ('One-shot target', GREEN, '^', ':'), 'Allen median corrected': ('Corrected set', VERM, 'D', '-.')}
    def draw(a_, kind, zoom=False):
        for c, g in nz[nz.noise == kind].groupby('config', sort=False):
            g = g.sort_values('relative_sd'); lab, col, mk, ls = sty[c]
            a_.errorbar(g.relative_sd, g.rate * 100, yerr=[(g.rate - g.cp_lo) * 100, (g.cp_hi - g.rate) * 100], color=col, marker=mk, ms=3.5 if not zoom else 3, ls=ls, capsize=1.5, lw=1)
    for a_, kind, ch in [(ax[0], 'ou', 'a'), (ax[1], 'shot', 'b')]:
        draw(a_, kind); a_.set_ylim(0, 105); a_.set_xlabel('Relative SD of input conductance'); letter(a_, ch, 'FigS2', dx=-0.2 if ch == 'a' else -0.08)
        xr = (nz[nz.noise == kind].relative_sd.min() - 0.02, nz[nz.noise == kind].relative_sd.max() + 0.02); a_.set_xlim(*xr)
        ins = a_.inset_axes([0.14, 0.12, 0.52, 0.4]); draw(ins, kind, True); ins.set_ylim(60, 101); ins.set_xlim(*xr); ins.tick_params(labelsize=8)
        a_.add_patch(Rectangle((xr[0], 60), xr[1] - xr[0], 41, fill=False, ec=GREY, ls='--', lw=0.8))
    ax[0].set_ylabel('Full XOR table correct (%)')
    h = [plt.Line2D([], [], color=v[1], marker=v[2], ls=v[3], ms=4) for v in sty.values()]; fig.legend(h, [v[0] for v in sty.values()], loc='upper center', ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.subplots_adjust(left=0.085, right=0.99, top=0.88, bottom=0.17, wspace=0.2); save(fig, 'FigS2')
def figS3():
    h = R('parameter_heterogeneity_mc.csv'); fig, ax = plt.subplots(figsize=(W1, 2.7))
    ax.errorbar(h.cv * 100, h.rate * 100, yerr=[(h.rate - h.ci_lo) * 100, (h.ci_hi - h.rate) * 100], color=BLUE, marker='o', ms=4, capsize=2)
    ax.set_xlabel('Relative SD of parameters (%)'); ax.set_ylabel('Runs still computing XOR (%)'); ax.set_ylim(0, 105); ax.set_xticks([1, 2, 5, 10]); fig.subplots_adjust(left=0.2, right=0.97, top=0.97, bottom=0.2); save(fig, 'FigS3')
def figS4():
    p0 = m.Params(); thv = np.linspace(-40, 20, 61); gev = np.linspace(0.5, 4.0, 36)
    Z = np.array([[m.classify(p0.with_(g_exc=g, v_shunt_th=t_))[0] == 'XOR' for t_ in thv] for g in gev])
    lo = np.array([m.gate_window(g, p0.E_L)[0] for g in gev]); hi = np.array([m.gate_window(g, p0.E_L)[1] for g in gev])
    fig, ax = plt.subplots(figsize=(W1, 3.1)); ax.imshow(Z, origin='lower', aspect='auto', cmap=plt.matplotlib.colors.ListedColormap(['#EAF2FA', BLUE]), extent=[thv[0], thv[-1], gev[0], gev[-1]], interpolation='nearest')
    ax.plot(lo, gev, color=VERM, ls='--', lw=1.3, label='Window lower edge'); ax.plot(hi, gev, color=VERM, ls='-', lw=1.3, label='Window upper edge')
    ax.set_xlim(-40, 20); ax.set_ylim(0.5, 4.0); ax.set_xlabel(r'Gate threshold $v_{\mathrm{shunt,th}}$ (mV)'); ax.set_ylabel(LAB_GE)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=1, frameon=False); fig.subplots_adjust(left=0.19, right=0.97, top=0.98, bottom=0.34); save(fig, 'FigS4')
def figS5():
    S = R('parameter_sweep_fine_results.csv'); p0 = m.Params(); E0 = p0.E_L
    gsv, gcv = np.sort(S.g_shunt_max.unique()), np.sort(S.g_c.unique()); Z = np.zeros((len(gcv), len(gsv)), bool)
    for r in S.itertuples(): Z[np.searchsorted(gcv, r.g_c), np.searchsorted(gsv, r.g_shunt_max)] = r.function == 'XOR'
    GS, GC = np.meshgrid(gsv, gcv); sg = lambda z: 1 / (1 + np.exp(-z)); vd = E0 / (1 + p0.g_exc); v1 = vd - E0; v2 = 2 * v1
    g1 = GS * sg((v1 - (p0.v_shunt_th - E0)) / p0.v_shunt_slope); g2 = GS * sg((v2 - (p0.v_shunt_th - E0)) / p0.v_shunt_slope)
    V1 = (E0 + GC * (vd + E0) + g1 * p0.E_shunt) / (1 + 2 * GC + g1); V2 = (E0 + GC * 2 * vd + g2 * p0.E_shunt) / (1 + 2 * GC + g2)
    fig, ax = plt.subplots(figsize=(W1, 3.3)); ax.imshow(Z, origin='lower', aspect='auto', cmap=plt.matplotlib.colors.ListedColormap(['#EAF2FA', BLUE]), extent=[gsv[0], gsv[-1], gcv[0], gcv[-1]], interpolation='nearest')
    ax.contour(GS, GC, V1 - p0.V_th, levels=[0], colors=[VERM], linestyles='--', linewidths=1.3); ax.contour(GS, GC, p0.V_th - V2, levels=[0], colors=[ORANGE], linestyles=':', linewidths=1.8)
    ax.plot([], [], color=VERM, ls='--', lw=1.3, label='One input reaches threshold'); ax.plot([], [], color=ORANGE, ls=':', lw=1.8, label='Two inputs stay below threshold')
    ax.set_xlim(0, 50); ax.set_ylim(1, 6); ax.set_xlabel(LAB_GSM); ax.set_ylabel(LAB_GC); ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.19), frameon=False)
    fig.subplots_adjust(left=0.17, right=0.97, top=0.98, bottom=0.33); save(fig, 'FigS5')
def figS6():
    e = R('E5_equal_conditions_summary.csv')
    def lab(s):
        r, *rest = s.split('|'); rule = {'btsp(sigma=0.0)': r'One-shot, $\sigma = 0$', 'btsp(sigma=1.0)': r'One-shot, $\sigma = 1$', 'covHebb': 'Covariance-type', 'gradual': 'Gradual'}[r]
        box = {'boxA': 'box A', 'boxC': 'box C'}[rest[0]]; bd = {'origBounds': 'original bounds', 'wideBounds': 'wide bounds'}[rest[1]] if len(rest) > 1 else ''
        return f'{rule}, {box}' + (f', {bd}' if bd else '')
    order = ['btsp(sigma=0.0)|boxA', 'btsp(sigma=0.0)|boxC', 'btsp(sigma=1.0)|boxA', 'btsp(sigma=1.0)|boxC'] + [f'{r}|{b}|{bd}' for r in ('covHebb', 'gradual') for b in ('boxA', 'boxC') for bd in ('origBounds', 'wideBounds')]
    e = e.set_index('label').loc[order].reset_index(); fig, ax = plt.subplots(figsize=(W2, 3.6)); y = np.arange(len(e))
    cols = [BLUE] * 4 + [GREEN] * 4 + [VERM] * 4
    ax.barh(y, e.rate * 100, color=cols, xerr=[(e.rate - e.cp_lo) * 100, (e.cp_hi - e.rate) * 100], error_kw=dict(lw=1, capsize=2), height=0.65)
    for yi, r in zip(y, e.itertuples()): ax.text(min(r.cp_hi * 100 + 1.5, 108), yi, f'{r.rate * 100:.0f}%', va='center')
    ax.set_yticks(y); ax.set_yticklabels([lab(s) for s in e.label]); ax.invert_yaxis(); ax.set_xlim(0, 112); ax.set_xticks(range(0, 101, 20)); ax.set_xlabel('Runs reaching XOR (%)')
    fig.subplots_adjust(left=0.36, right=0.99, top=0.985, bottom=0.14); save(fig, 'FigS6')

if __name__ == '__main__':
    for f in [fig1, fig2, fig3, fig4, fig5, fig6, fig7, fig8, fig9, fig10, fig11, fig12, fig13, fig14, figS1, figS2, figS3, figS4, figS5, figS6]:
        try: f(); print('ok', f.__name__, flush=True)
        except Exception as ex:
            import traceback; print('FAILED', f.__name__, repr(ex)); traceback.print_exc()
    json.dump(dict(checks=CHECK, letters=LETTERS), open(f'{OUT}/figure_checks.json', 'w'), indent=1)
