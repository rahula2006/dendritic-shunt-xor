"""Phase 9 -- remaining reviewer-directed analyses.
usage:  python phase9_remaining.py A|B|C [--quick]
  A : (A1) BTSP kernel / timing -> success mapping, (A2) dependence of the XOR fraction on grid bounds,
      (A3) time-step dependence of the original phase diagram, (A4) post-correction phase diagram + tolerance
  B : genuine (unsupervised) Hebbian and covariance-Hebbian rules tested on the same task
  C : per-neuron conductance search over all Allen neurons (multiprocessing)
Requires results of phases 1-8 only for A4 (post_correction_sweep.csv); everything else is self-contained.

Produces: data for Fig. 6 (kernel mapping), Fig. 11 (per-neuron search) and Section 3.8 (box bounds, time-step dependence, target-free rules)
Inputs:   data/allen_human_ephys_features.csv
Outputs:  timing_kernel_mapping.csv, success_vs_update_fraction_k.csv, xor_fraction_vs_grid_bounds.csv, phase_diagram_dt_dependence.csv, post_correction_one_at_a_time.csv, post_correction_tolerance.csv, learning_true_hebbian_results.csv, ... (9 files); figures in results/figures/: fig_btsp_kernel_and_k_mapping, fig_phase_diagram_post_correction, fig_per_neuron_tuned_search
Run:      python scripts/phase9_remaining.py A|B|C [--quick]
"""
import os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]   # repository root
sys.path.insert(0, str(ROOT / 'src'))
os.chdir(ROOT)                               # relative paths (data/, results/) resolve from the repository root
import math
from common import *


def clopper(k, n):
    return m.clopper_pearson(int(k), int(n))


# ----------------------------------------------------------------------------------------------- A1
def A1(quick):
    """R1-3 / R2-5: explain the BTSP kernel and WHY timing matters in this implementation."""
    ge_t, gs_t = m.get_btsp_targets()
    rng = np.random.default_rng(21)
    K = lambda d: np.where(d <= 0, np.exp(d / 0.5), np.exp(-d / 3.0))   # same form as m.btsp_kernel
    n_mc = 4000 if quick else 20000
    rows = []
    for s in np.linspace(0, 3, 13):
        d1 = rng.normal(0, s, n_mc) if s > 0 else np.zeros(n_mc)
        d2 = rng.normal(0, s, n_mc) if s > 0 else np.zeros(n_mc)
        k = np.clip((K(d1) + K(d2)) / 2.0, 0, 1)
        rows.append(dict(sigma=s, mean_k=k.mean(), sd_k=k.std(), p10_k=np.percentile(k, 10),
                         p50_k=np.percentile(k, 50), p90_k=np.percentile(k, 90)))
    mk = pd.DataFrame(rows)
    mk.to_csv(f'{R}/timing_kernel_mapping.csv', index=False)
    # success probability as a function of the update fraction k itself (the quantity jitter actually acts on)
    n_init = 100 if quick else 400
    rows = []
    for k in np.linspace(0, 1, 21):
        r = np.random.default_rng(int(1000 + k * 100)); ok = 0
        for _ in range(n_init):
            e0, s0 = r.uniform(0.9, 1.6), r.uniform(0, 10)
            e1 = e0 + k * (ge_t - e0); s1 = s0 + k * (gs_t - s0)
            ok += m.classify(m.Params(g_exc=e1, g_shunt_max=s1))[0] == 'XOR'
        lo, hi = clopper(ok, n_init)
        rows.append(dict(k=k, n=n_init, success=ok, rate=ok / n_init, cp_lo=lo, cp_hi=hi))
    sk = pd.DataFrame(rows)
    sk.to_csv(f'{R}/success_vs_update_fraction_k.csv', index=False)
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.5))
    dt = np.linspace(-3, 6, 400)
    ax[0].plot(dt, K(dt)); ax[0].set_xlabel('dt = input time minus plateau time (kernel time units; sign convention of the code)')
    ax[0].set_ylabel('kernel K(dt)'); ax[0].set_title('kernel used in the code (tau_rise=0.5, tau_decay=3.0)', fontsize=8)
    ax[1].errorbar(mk.sigma, mk.mean_k, yerr=mk.sd_k, marker='o', capsize=2)
    ax[1].set_xlabel('jitter sigma'); ax[1].set_ylabel('update fraction k (mean +/- SD)')
    ax[2].errorbar(sk.k, sk.rate * 100, yerr=[(sk.rate - sk.cp_lo) * 100, (sk.cp_hi - sk.rate) * 100], marker='o', capsize=2)
    ax[2].set_xlabel('update fraction k'); ax[2].set_ylabel('% initial conditions reaching XOR')
    savefig('fig_btsp_kernel_and_k_mapping')
    first = sk[sk.rate > 0.5].k.min() if (sk.rate > 0.5).any() else float('nan')
    logline(f'A1 done: BTSP success needs update fraction k >= ~{first:.2f} for >50% of initial conditions; mean k at sigma=3 is {mk.mean_k.iloc[-1]:.3f}')


# ----------------------------------------------------------------------------------------------- A2
def A2(quick):
    """XOR fraction depends on the swept box: quantify (reviewer concern about 15.87% being grid-dependent)."""
    gs = np.arange(0, 100.1, 2.0 if quick else 1.0)
    gc = np.arange(0.5, 12.01, 0.5 if quick else 0.25)
    G = np.zeros((len(gc), len(gs)), dtype=bool)
    for i, c in enumerate(gc):
        for j, s in enumerate(gs):
            G[i, j] = m.classify(m.Params(g_shunt_max=float(s), g_c=float(c)))[0] == 'XOR'
    rows = []
    for gs_hi in [20, 30, 40, 50, 75, 100]:
        for (c_lo, c_hi) in [(1, 6), (0.5, 8), (0.5, 12), (2, 5)]:
            mask = (gs[None, :] <= gs_hi) & (gc[:, None] >= c_lo) & (gc[:, None] <= c_hi)
            rows.append(dict(g_shunt_max_range=f'0-{gs_hi}', g_c_range=f'{c_lo}-{c_hi}', n_cells=int(mask.sum()),
                             xor_fraction=float(G[mask].mean()) if mask.any() else math.nan))
    T = pd.DataFrame(rows); T.to_csv(f'{R}/xor_fraction_vs_grid_bounds.csv', index=False)
    ref = T[(T.g_shunt_max_range == '0-50') & (T.g_c_range == '1-6')].xor_fraction.iloc[0]
    logline(f'A2 done: XOR fraction ranges {T.xor_fraction.min():.1%} - {T.xor_fraction.max():.1%} across bounds; reference box (0-50, 1-6) = {ref:.1%}')
    print(T.round(3).to_string())


# ----------------------------------------------------------------------------------------------- A3
def A3(quick):
    """Numerical robustness of the phase diagram itself: does the 26x16 classification change with dt?"""
    gs = np.linspace(0, 50, 26); gc = np.linspace(1, 6, 16)
    def classes(dt):
        return np.array([[m.classify(m.Params(g_shunt_max=float(s), g_c=float(c), dt=dt))[0] for s in gs] for c in gc])
    ref = classes(0.1); rows = []
    for dt in ([0.2, 0.05] if quick else [0.2, 0.05, 0.025]):
        C = classes(dt)
        rows.append(dict(dt=dt, xor_fraction=float((C == 'XOR').mean()), cells_changed_vs_dt0p1=int((C != ref).sum()), n_cells=int(C.size)))
    rows.append(dict(dt=0.1, xor_fraction=float((ref == 'XOR').mean()), cells_changed_vs_dt0p1=0, n_cells=int(ref.size)))
    T = pd.DataFrame(rows).sort_values('dt'); T.to_csv(f'{R}/phase_diagram_dt_dependence.csv', index=False)
    logline('A3 done: ' + '; '.join(f'dt={r.dt}: XOR {r.xor_fraction:.2%}, changed cells {r.cells_changed_vs_dt0p1}' for r in T.itertuples()))


# ----------------------------------------------------------------------------------------------- A4
def A4(quick):
    """Post-correction phase diagram figure (from saved sweep) + one-at-a-time tolerance in the corrected regime."""
    f = f'{R}/post_correction_sweep.csv'
    if os.path.exists(f):
        S = pd.read_csv(f)
        gsv = np.sort(S.g_shunt_max.unique()); gcv = np.sort(S.g_c.unique())
        lab = {'XOR': 0, 'AND': 1, 'OR': 2, 'other': 3}
        Z = np.full((len(gcv), len(gsv)), 3)
        for r in S.itertuples():
            Z[np.searchsorted(gcv, r.g_c), np.searchsorted(gsv, r.g_shunt_max)] = lab[r.function]
        cmap = matplotlib.colors.ListedColormap(['#4c72b0', '#c44e52', '#dd8fb0', '#cccccc'])
        fig, ax = plt.subplots(figsize=(6, 4.3))
        ax.imshow(Z, origin='lower', aspect='auto', cmap=cmap, vmin=0, vmax=3, extent=[gsv[0], gsv[-1], gcv[0], gcv[-1]])
        for k, nm in enumerate(['XOR', 'AND', 'OR', 'other']):
            ys, xs = np.where(Z == k)
            if len(xs):
                ax.text(gsv[0] + (gsv[-1] - gsv[0]) * xs.mean() / max(Z.shape[1] - 1, 1),
                        gcv[0] + (gcv[-1] - gcv[0]) * ys.mean() / max(Z.shape[0] - 1, 1), nm, ha='center', va='center', weight='bold')
        ax.plot(60, 12, 'k*', ms=11); ax.set_xlabel('g_shunt_max (x leak)'); ax.set_ylabel('g_c (x leak)')
        ax.set_title('Allen-median regime, g_exc=15, derived v_shunt_th (star = corrected set)', fontsize=7)
        savefig('fig_phase_diagram_post_correction')
    else:
        logline('A4: post_correction_sweep.csv not found -> figure skipped (run phase 8 first).')
    a = pd.read_csv('data/allen_human_ephys_features.csv')
    E, tau, V = a.vrest.median(), a.tau.median(), a.threshold_v_long_square.median()
    th = m.derived_v_shunt_th(15.0, E)
    base = m.allen_params(E, tau, V, g_exc=15.0, g_c=12.0, g_shunt_max=60.0, v_shunt_th=th, T=200.0)
    rows = []
    for name in ['g_exc', 'g_c', 'g_shunt_max', 'tau_d', 'v_shunt_slope']:
        b = getattr(base, name)
        for pc in [-20, -10, -5, -2, -1, 1, 2, 5, 10, 20]:
            kw = {name: b * (1 + pc / 100.0)}
            if name == 'tau_d': kw['tau_s'] = kw['tau_d']
            rows.append(dict(param=name, change=pc, unit='%', function=m.classify(base.with_(**kw))[0]))
    for name in ['E_L', 'V_th', 'v_shunt_th']:
        b = getattr(base, name)
        for d in [-5, -3, -2, -1, -0.5, 0.5, 1, 2, 3, 5]:
            kw = {name: b + d}
            if name == 'E_L': kw['E_shunt'] = b + d
            rows.append(dict(param=name, change=d, unit='mV', function=m.classify(base.with_(**kw))[0]))
    S2 = pd.DataFrame(rows); S2.to_csv(f'{R}/post_correction_one_at_a_time.csv', index=False)
    tr = []
    for name, g in S2.groupby('param', sort=False):
        d = g.set_index('change').function
        neg = sorted([c for c in d.index if c < 0], reverse=True); pos = sorted([c for c in d.index if c > 0])
        lo = 0
        for c in neg:
            if d[c] == 'XOR': lo = c
            else: break
        hi = 0
        for c in pos:
            if d[c] == 'XOR': hi = c
            else: break
        tr.append(dict(param=name, unit=g.unit.iloc[0], tolerated_lo=lo, tolerated_hi=hi))
    TR = pd.DataFrame(tr); TR.to_csv(f'{R}/post_correction_tolerance.csv', index=False); print(TR.to_string())
    logline('A4 done.')


# ----------------------------------------------------------------------------------------------- B
def hebbian_train(seed, variant, epochs=150, eta_e=0.02, eta_s=1.0, bounds=((0.9, 1.6), (0.0, 50.0)),
                  init=((1.0, 1.5), (2.0, 8.0)), g_c=3.7):
    """Unsupervised Hebbian rules: NO target is used anywhere.
       plain      : dg_exc = eta_e * pre_exc * y ;  dg_shunt = eta_s * gate * y
       covariance : same but post term is (y - mean_y over the 4 patterns) -> Hebbian with sliding threshold
       pre_exc = fraction of the two inputs that are active; gate = shunt activation (0-1) = presynaptic drive of the shunt;
       y = same smooth post-synaptic readout used by the gradual rule (-50 mV reference, beta=0.5)."""
    rng = np.random.default_rng(seed)
    ge = rng.uniform(*init[0]); gs = rng.uniform(*init[1])
    for _ in range(epochs):
        stats = []
        for (x1, x2) in m.PATTERNS:
            p = m.Params(g_exc=ge, g_shunt_max=gs, g_c=g_c)
            r = m.simulate(x1, x2, p, spiking=False, record=True)
            y = 1.0 / (1.0 + math.exp(-0.5 * (r['peak'] + 50.0)))
            gate = float(r['g_shunt'].max() / gs) if gs > 1e-9 else 0.0
            stats.append(((x1 + x2) / 2.0, gate, y))
        ybar = sum(s[2] for s in stats) / 4.0 if variant == 'covariance' else 0.0
        for pre_e, gate, y in stats:
            post = y - ybar
            ge = float(np.clip(ge + eta_e * pre_e * post, *bounds[0]))
            gs = float(np.clip(gs + eta_s * gate * post, *bounds[1]))
    return ge, gs


def B(quick):
    n = 8 if quick else 30
    rows = []
    for variant in ['plain', 'covariance']:
        for s in range(n):
            ge, gs = hebbian_train(9000 + s, variant, epochs=60 if quick else 150)
            nm, out = m.classify(m.Params(g_exc=ge, g_shunt_max=gs))
            rows.append(dict(variant=variant, seed=s, g_exc=ge, g_shunt_max=gs, function=nm, outputs=str(out)))
    D = pd.DataFrame(rows); D.to_csv(f'{R}/learning_true_hebbian_results.csv', index=False)
    S = D.groupby('variant').function.value_counts().unstack(fill_value=0); S.to_csv(f'{R}/learning_true_hebbian_summary.csv'); print(S)
    logline(f'B done ({n} seeds per variant). Outcome counts: ' + S.to_dict('index').__repr__())


# ----------------------------------------------------------------------------------------------- C
def C(quick):
    import neuron_search as ns
    a = pd.read_csv('data/allen_human_ephys_features.csv')
    tasks = [(int(i), float(r.vrest), float(r.tau), float(r.threshold_v_long_square), 200.0) for i, r in a.iterrows()]
    if quick: tasks = tasks[:40]
    res = None
    try:
        from concurrent.futures import ProcessPoolExecutor
        workers = max(1, min((os.cpu_count() or 2) - 1, 12))
        with ProcessPoolExecutor(max_workers=workers) as ex:
            res = list(ex.map(ns.search_one, tasks, chunksize=4))
    except Exception as e:
        logline(f'C: multiprocessing failed ({e!r}); falling back to serial execution')
        res = [ns.search_one(t) for t in tasks]
    D = pd.DataFrame(res); D['specimen_id'] = [a.specimen_id[i] for i in D['index']] if 'specimen_id' in a else np.nan
    D.to_csv(f'{R}/per_neuron_tuned_search.csv', index=False)
    n = len(D); k = int(D.found.sum()); lo, hi = clopper(k, n)
    nonb = D[D.ceiling_blocked == 0]
    k2 = int(nonb.found.sum()); lo2, hi2 = clopper(k2, len(nonb)) if len(nonb) else (math.nan, math.nan)
    logline(f'C done: neuron-specific conductances give XOR in {k}/{n} neurons ({k/n:.1%}, CP95 {lo:.3f}-{hi:.3f}); '
            f'among {len(nonb)} neurons NOT blocked by the E_L/2 ceiling: {k2} ({k2/max(len(nonb),1):.1%}, CP95 {lo2:.3f}-{hi2:.3f}); '
            f'{int(D.verified_long_T.sum())} of the {k} confirmed with T=max(200,8*tau); errors={int((D.error!="").sum())}')
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    c = np.where(D.found == 1, 'tab:red', np.where(D.ceiling_blocked == 1, 'k', 'tab:blue'))
    ax[0].scatter(D.V_th, D.E_L, c=c, s=8); ax[0].set_xlabel('V_th (mV)'); ax[0].set_ylabel('E_L (mV)')
    ax[0].set_title('red=XOR found, black=above E_L/2 ceiling, blue=not found', fontsize=7)
    f_ = D[D.found == 1]
    if len(f_):
        ax[1].hist(f_.g_exc, bins=[0, 4, 6, 10, 13, 17, 25, 35, 50, 70]); ax[1].set_xlabel('smallest g_exc that works (x leak)')
        ax[2].scatter(f_.margin_fire_mV, f_.margin_silent_mV, s=8); ax[2].set_xlabel('single-input margin above V_th (mV)'); ax[2].set_ylabel('double-input margin below V_th (mV)')
    savefig('fig_per_neuron_tuned_search')


if __name__ == '__main__':
    part = sys.argv[1] if len(sys.argv) > 1 else 'A'
    quick = '--quick' in sys.argv
    if part == 'A':
        for fn in (A1, A2, A3, A4):
            try: fn(quick)
            except Exception as e: logline(f'{fn.__name__} FAILED: {e!r}')
    elif part == 'B': B(quick)
    elif part == 'C': C(quick)
    else: print('usage: phase9_remaining.py A|B|C [--quick]')
    logline(f'Phase9{part} finished')
