"""phase11_final_figures.py -- figures requested by reviewers (R3-m1) and publication-ready versions.
usage: python phase11_final_figures.py
Needs: dendritic_xor_model.py, common.py, phase10_workers.py, data/allen_human_ephys_features.csv and results CSVs from earlier phases.
No titles are embedded in the images; captions belong in the manuscript ("Figure N. ...").
Each figure is wrapped in try/except so one failure does not stop the others.

Produces: earlier version of the final figures (superseded by make_figures.py)
Inputs:   data/allen_human_ephys_features.csv, jitter_results.csv, jitter_margin_dependence.csv, capture_volume_results.csv
Outputs:  final_before_after_learning.csv; figures in results/figures/: fig_final_jitter, fig_final_jitter_margin, fig_final_capture_volume
Run:      python scripts/phase11_final_figures.py
"""
import os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]   # repository root
sys.path.insert(0, str(ROOT / 'src'))
os.chdir(ROOT)                               # relative paths (data/, results/) resolve from the repository root
import traceback
from common import *
import phase10_workers as w

BOXC = ((0.3, 3.0), (0.0, 80.0)); BND_W = ((0.3, 3.0), (0.0, 100.0))
PAT = m.PATTERNS


def traces(p, ax_col, label_row=True):
    """Draw branch voltages, summed depolarisation, shunt conductance and soma voltage for 4 patterns (4 columns x 4 rows)."""
    pass


def fig_traces(p, name, ymax_note=None):
    fig, axes = plt.subplots(4, 4, figsize=(13, 8), sharex=True)
    for j, (x1, x2) in enumerate(PAT):
        r = m.simulate(x1, x2, p, record=True)
        vsum = (r['Vd1'] - p.E_L) + (r['Vd2'] - p.E_L)
        axes[0, j].plot(r['t'], r['Vd1'], label='branch 1'); axes[0, j].plot(r['t'], r['Vd2'], '--', label='branch 2')
        axes[1, j].plot(r['t'], vsum, 'k'); axes[1, j].axhline(p.v_shunt_th - p.E_L, color='r', ls=':', lw=1)
        axes[2, j].plot(r['t'], r['g_shunt'], 'm')
        axes[3, j].plot(r['t'], r['Vs'], 'C1'); axes[3, j].axhline(p.V_th, color='k', ls='--', lw=0.8)
        axes[0, j].set_title(f'inputs ({x1},{x2}): {r["n_spikes"]} spikes', fontsize=9)
        axes[3, j].set_xlabel('time (ms)')
    axes[0, 0].set_ylabel('branch voltage (mV)'); axes[1, 0].set_ylabel('summed depolarisation (mV)')
    axes[2, 0].set_ylabel('shunt conductance (x leak)'); axes[3, 0].set_ylabel('soma voltage (mV)')
    axes[0, 0].legend(fontsize=7)
    savefig(name)


def F_corrected_traces():
    a = pd.read_csv('data/allen_human_ephys_features.csv')
    E, tau, V = a.vrest.median(), a.tau.median(), a.threshold_v_long_square.median()
    p = m.allen_params(E, tau, V, g_exc=15.0, g_c=12.0, g_shunt_max=60.0, v_shunt_th=m.derived_v_shunt_th(15.0, E), T=200.0)
    fig_traces(p, 'fig_final_corrected_model_traces')
    logline('F1 corrected-model traces done')


def _before_after(rules, name):
    """rules: list of (label, p_before, p_after). Shows soma voltage for patterns (1,0) and (1,1) before and after learning."""
    fig, axes = plt.subplots(len(rules), 4, figsize=(13, 2.6 * len(rules)), sharex=True)
    if len(rules) == 1: axes = axes[None, :]
    for i, (lab, pb, pa) in enumerate(rules):
        for j, (tag, p) in enumerate([('before', pb), ('after', pa)]):
            for k, x in enumerate([(1, 0), (1, 1)]):
                r = m.simulate(x[0], x[1], p, record=True); ax = axes[i, j * 2 + k]
                ax.plot(r['t'], r['Vs'], 'C1'); ax.axhline(p.V_th, color='k', ls='--', lw=0.8)
                ax.set_title(f'{lab}: {tag}, inputs {x}, {r["n_spikes"]} spikes', fontsize=7)
                if i == len(rules) - 1: ax.set_xlabel('time (ms)')
        axes[i, 0].set_ylabel('soma voltage (mV)')
    savefig(name)


def F_before_after():
    seed = 424242
    # gradual rule (original bounds/init)
    e0, s0 = np.random.default_rng(seed).uniform(1.0, 1.5), None
    r_ = np.random.default_rng(seed); e0 = r_.uniform(1.0, 1.5); s0 = r_.uniform(2.0, 8.0)
    ge, gs, *_ = m.train_gradual(seed=seed)
    # BTSP-style, sigma=0, original BTSP box
    ge_t, gs_t = m.get_btsp_targets(); r2 = np.random.default_rng(seed); be0 = r2.uniform(0.9, 1.6); bs0 = r2.uniform(0.0, 10.0)
    be1, bs1, _ = m.one_shot_btsp(be0, bs0, ge_t, gs_t, 0.0, seed=seed)
    # covariance-Hebbian, wide box and bounds
    r3 = np.random.default_rng(seed); ce0 = r3.uniform(*BOXC[0]); cs0 = r3.uniform(*BOXC[1])
    d = w.hebb_worker(('fig', seed, 'cov', 0.02, 1.0, 150, BOXC, BND_W))
    rules = [('gradual (error-driven)', m.Params(g_exc=e0, g_shunt_max=s0), m.Params(g_exc=ge, g_shunt_max=gs)),
             ('one-shot BTSP-style', m.Params(g_exc=be0, g_shunt_max=bs0), m.Params(g_exc=be1, g_shunt_max=bs1)),
             ('covariance-Hebbian (exploratory)', m.Params(g_exc=ce0, g_shunt_max=cs0), m.Params(g_exc=d['g_exc'], g_shunt_max=d['g_shunt_max']))]
    _before_after(rules, 'fig_final_before_after_learning')
    pd.DataFrame([dict(rule=l, g_exc_before=b.g_exc, g_shunt_before=b.g_shunt_max, g_exc_after=a_.g_exc, g_shunt_after=a_.g_shunt_max,
                       function_before=m.classify(b)[0], function_after=m.classify(a_)[0]) for l, b, a_ in rules]).to_csv(f'{R}/final_before_after_learning.csv', index=False)
    logline('F2 before/after learning done')


def F_jitter():
    J = pd.read_csv(f'{R}/jitter_results.csv')
    fig, ax = plt.subplots(figsize=(5, 3.6))
    ax.errorbar(J.sigma, J.rate * 100, yerr=[(J.rate - J.cp_lo) * 100, (J.cp_hi - J.rate) * 100], marker='o', capsize=2)
    ax.set_xlabel('timing jitter, sigma (kernel time units)'); ax.set_ylabel('one-shot success (%)')
    savefig('fig_final_jitter')
    M = pd.read_csv(f'{R}/jitter_margin_dependence.csv')
    fig, ax = plt.subplots(figsize=(5, 3.6))
    for gm, g in M.groupby('gs_margin'): ax.plot(g.sigma, g.rate * 100, marker='o', label=f'target margin x{gm}')
    ax.legend(fontsize=7); ax.set_xlabel('timing jitter, sigma'); ax.set_ylabel('one-shot success (%)'); savefig('fig_final_jitter_margin')
    logline('F3 jitter figures done')


def F_capture():
    C = pd.read_csv(f'{R}/capture_volume_results.csv')
    piv = C.pivot_table(index='box', columns='rule', values='rate')
    lo = C.pivot_table(index='box', columns='rule', values='cp_lo'); hi = C.pivot_table(index='box', columns='rule', values='cp_hi')
    fig, ax = plt.subplots(figsize=(9, 3.8)); x = np.arange(len(piv)); k = len(piv.columns); wd = 0.8 / k
    for i, c in enumerate(piv.columns):
        ax.bar(x + i * wd, piv[c] * 100, wd, yerr=[(piv[c] - lo[c]) * 100, (hi[c] - piv[c]) * 100], capsize=1.5, label=c)
    ax.set_xticks(x + 0.4 - wd / 2); ax.set_xticklabels(piv.index); ax.set_ylabel('% reaching XOR'); ax.legend(fontsize=5, ncol=2)
    savefig('fig_final_capture_volume')
    logline('F4 capture-volume figure done')


def F_default_and_post_phase():
    fig_traces(m.Params(), 'fig_final_default_model_traces')
    logline('F5 default traces done')


if __name__ == '__main__':
    for fn in (F_corrected_traces, F_before_after, F_jitter, F_capture, F_default_and_post_phase):
        try:
            fn()
        except Exception as e:
            logline(f'{fn.__name__} FAILED: {e!r}\n' + traceback.format_exc()[-800:])
