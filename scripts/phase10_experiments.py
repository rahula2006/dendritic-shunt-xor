"""Phase 10 -- experiments E1..E7 (core) and X1..X5 (extensions).
usage:  python phase10_experiments.py E1 [E2 ...] [--quick]        (names: E1..E7, X1..X5, or ALL)
Needs: dendritic_xor_model.py, common.py, phase10_workers.py, data/allen_human_ephys_features.csv.
Optional (used if present from earlier phases): results/parameter_sweep_fine_results.csv,
results/per_neuron_tuned_search.csv, results/corrected_model_results.csv.
Every experiment is wrapped so that a failure is logged and the others still run.

Produces: data for Fig. 12, Table 7, Fig. S1 to S6 and Tables S1 to S11 (extensions E1 to E7 and X1 to X5)
Inputs:   corrected_model_results.csv, per_neuron_tuned_search.csv
Outputs:  E1_cap_search_per_neuron.csv, E1_cap_summary.csv, E2_interneuron_variant.csv, E3_analytic_vs_simulation.csv, E3_gate_window_vs_simulation.csv, E4_sobol_indices.csv, E4_sobol_ranges.csv, ... (21 files); figures in results/figures/: fig_E1_conductance_cap, fig_E3_analytic_boundaries, fig_E3_gate_window, fig_E4_sobol, fig_E5_equal_conditions, ... (6 files)
Run:      python scripts/phase10_experiments.py E1|E2|E3|E4|E5|E6|E7|X1|X2|X3|X4|X5 [--quick]
"""
import os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]   # repository root
sys.path.insert(0, str(ROOT / 'src'))
os.chdir(ROOT)                               # relative paths (data/, results/) resolve from the repository root
import math, traceback
from common import *
import phase10_workers as w

QUICK = '--quick' in sys.argv
ALLEN = 'data/allen_human_ephys_features.csv'
BOXA = ((1.0, 1.5), (2.0, 8.0))                 # original gradual-rule initial box
BOXC = ((0.3, 3.0), (0.0, 80.0))                # wide initial box
BND_O = ((0.9, 1.6), (0.0, 50.0))               # original clipping bounds
BND_W = ((0.3, 3.0), (0.0, 100.0))              # wide clipping bounds


def pmap(fn, tasks, chunksize=2):
    """Parallel map with serial fallback (e.g. if the pool cannot start)."""
    try:
        from concurrent.futures import ProcessPoolExecutor
        nw = max(1, min((os.cpu_count() or 2) - 1, 12))
        with ProcessPoolExecutor(max_workers=nw) as ex:
            return list(ex.map(fn, tasks, chunksize=chunksize))
    except Exception as e:
        logline(f'  pool failed ({e!r}); running serially')
        return [fn(t) for t in tasks]


def cp(k, n):
    return m.clopper_pearson(int(k), int(n))


def allen_medians():
    a = pd.read_csv(ALLEN)
    return a.vrest.median(), a.tau.median(), a.threshold_v_long_square.median()


# ======================================================================================= E1
def E1():
    """Physiological-bounds search: smallest conductance cap (x leak) at which each neuron can compute XOR."""
    a = pd.read_csv(ALLEN)
    tasks = [(int(i), float(r.vrest), float(r.tau), float(r.threshold_v_long_square), 200.0) for i, r in a.iterrows()]
    if QUICK: tasks = tasks[:40]
    D = pd.DataFrame(pmap(w.cap_search, tasks, 4))
    if 'ri' in a.columns:
        D['ri_MOhm'] = [a.ri[i] for i in D['index']]
        D['g_exc_abs_nS'] = D.g_exc / D.ri_MOhm * 1000.0      # leak conductance = 1/ri (uS); x1000 -> nS
        D['g_c_abs_nS'] = D.g_c / D.ri_MOhm * 1000.0
    D.to_csv(f'{R}/E1_cap_search_per_neuron.csv', index=False)
    caps = sorted(set(w.GE) | set(w.GC)); rows = []
    for c in caps:
        k = int((D.cap_needed <= c).sum()); lo, hi = cp(k, len(D))
        rows.append(dict(cap_x_leak=c, n_neurons=len(D), n_xor=k, fraction=k / len(D), cp_lo=lo, cp_hi=hi))
    S = pd.DataFrame(rows); S.to_csv(f'{R}/E1_cap_summary.csv', index=False); print(S.round(3).to_string())
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    ax.errorbar(S.cap_x_leak, S.fraction * 100, yerr=[(S.fraction - S.cp_lo) * 100, (S.cp_hi - S.fraction) * 100], marker='o', capsize=2)
    ax.set_xscale('log'); ax.set_xlabel('conductance cap on g_exc and g_c (x leak)'); ax.set_ylabel('% of neurons computing XOR')
    savefig('fig_E1_conductance_cap')
    if 'g_exc_abs_nS' in D:
        f = D[D.found == 1]
        logline(f'E1 absolute g_exc needed (nS) percentiles 5/50/95: {np.percentile(f.g_exc_abs_nS,[5,50,95]).round(1).tolist()} (needs ri; compare with literature unitary synaptic conductances [unverified])')
    logline(f'E1 done: XOR reachable for {int(D.found.sum())}/{len(D)} neurons; fraction with cap<=3: {(D.cap_needed<=3).mean():.1%}, cap<=5: {(D.cap_needed<=5).mean():.1%}, cap<=12: {(D.cap_needed<=12).mean():.1%}')


# ======================================================================================= E2
def sim_inter(x1, x2, p, gci, th_frac, step, tau_inh, tau_i):
    """Two passive branches, LIF soma, and an interneuron (LIF) that reads both branch voltages. Each interneuron spike adds
    `step` to an exponentially decaying inhibitory conductance g_i that shunts the soma. The interneuron threshold is DERIVED
    from its own one-/two-input steady states (th_frac in (0,1) places it between them): no sigmoid gate, no free gate slope."""
    EL, Es, Esh = p.E_L, p.E_syn, p.E_shunt
    ge, gc, td, ts = p.g_exc, p.g_c, p.tau_d, p.tau_s
    vd = (EL + ge * Es) / (1.0 + ge)
    v_single = (EL + gci * (vd + EL)) / (1.0 + 2.0 * gci)
    v_double = (EL + gci * 2.0 * vd) / (1.0 + 2.0 * gci)
    Vth_i = v_single + th_frac * (v_double - v_single)

    def deriv(y):
        a, b, s, vi, gi = y
        da = (-(a - EL) + ge * x1 * (Es - a)) / td
        db = (-(b - EL) + ge * x2 * (Es - b)) / td
        ds = (-(s - EL) + gc * ((a - s) + (b - s)) - gi * (s - Esh)) / ts
        dv = (-(vi - EL) + gci * ((a - vi) + (b - vi))) / tau_i
        return (da, db, ds, dv, -gi / tau_inh)

    n = int(round(p.T / p.dt)); h = p.dt
    y = (EL, EL, EL, EL, 0.0); t = 0.0; refr = 0.0; refr_i = 0.0; spikes = 0; i_spikes = 0
    for _ in range(n):
        k1 = deriv(y)
        k2 = deriv(tuple(y[i] + 0.5 * h * k1[i] for i in range(5)))
        k3 = deriv(tuple(y[i] + 0.5 * h * k2[i] for i in range(5)))
        k4 = deriv(tuple(y[i] + h * k3[i] for i in range(5)))
        a, b, s, vi, gi = (y[i] + (h / 6.0) * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]) for i in range(5))
        if refr > 0.0: s = p.V_reset; refr -= h
        elif s >= p.V_th: spikes += 1; s = p.V_reset; refr = p.tau_ref - h
        if refr_i > 0.0: vi = p.V_reset; refr_i -= h
        elif vi >= Vth_i: gi += step; i_spikes += 1; vi = p.V_reset; refr_i = p.tau_ref - h
        y = (a, b, s, vi, gi); t += h
    return spikes


def classify_inter(p, **kw):
    out = tuple(int(sim_inter(x1, x2, p, **kw) > 0) for x1, x2 in m.PATTERNS)
    for nm, tt in m.TRUTH.items():
        if out == tt: return nm
    return 'other'


def E2():
    """Interneuron-mediated shunt versus the sigmoid gate (default and Allen-median regimes)."""
    rng = np.random.default_rng(31); rows = []
    N = 300 if QUICK else 2000
    p0 = m.Params()
    cnt = {'XOR': 0, 'AND': 0, 'OR': 0, 'other': 0}; ex = None
    for _ in range(N):
        d = dict(gci=rng.uniform(0.5, 10), th_frac=rng.uniform(0.05, 0.95), step=rng.uniform(2, 150), tau_inh=rng.uniform(1, 10), tau_i=rng.uniform(2, 15))
        p = p0.with_(g_exc=rng.uniform(0.5, 4), g_c=rng.uniform(0.5, 8))
        c = classify_inter(p, **d); cnt[c] += 1
        if c == 'XOR' and ex is None: ex = dict(g_exc=p.g_exc, g_c=p.g_c, **d)
    base = {'XOR': 0, 'AND': 0, 'OR': 0, 'other': 0}
    for _ in range(N):
        p = p0.with_(g_exc=rng.uniform(0.5, 4), g_c=rng.uniform(0.5, 8), g_shunt_max=rng.uniform(0, 80), v_shunt_th=rng.uniform(-45, 45), v_shunt_slope=rng.uniform(1, 10))
        base[m.classify(p)[0]] += 1
    rows.append(dict(regime='default', gate='interneuron (derived threshold)', n=N, xor=cnt['XOR'], rate=cnt['XOR'] / N, example=str(ex)))
    rows.append(dict(regime='default', gate='sigmoid on summed branch voltage', n=N, xor=base['XOR'], rate=base['XOR'] / N, example=''))
    E, tau, V = allen_medians(); pa = m.allen_params(E, tau, V, T=200.0)
    N2 = 60 if QUICK else 600; c2 = 0; ex2 = None
    for _ in range(N2):
        p = pa.with_(g_exc=rng.uniform(5, 40), g_c=rng.uniform(5, 40))
        d = dict(gci=rng.uniform(2, 40), th_frac=rng.uniform(0.05, 0.95), step=rng.uniform(5, 300), tau_inh=rng.uniform(1, 10), tau_i=rng.uniform(2, 20))
        if classify_inter(p, **d) == 'XOR':
            c2 += 1; ex2 = ex2 or dict(g_exc=p.g_exc, g_c=p.g_c, **d)
    rows.append(dict(regime='Allen median', gate='interneuron (derived threshold)', n=N2, xor=c2, rate=c2 / N2, example=str(ex2)))
    T = pd.DataFrame(rows)
    T['cp_lo'] = [cp(r.xor, r.n)[0] for r in T.itertuples()]; T['cp_hi'] = [cp(r.xor, r.n)[1] for r in T.itertuples()]
    T.to_csv(f'{R}/E2_interneuron_variant.csv', index=False); print(T.round(3).to_string())
    logline('E2 done: ' + '; '.join(f'{r.regime}/{r.gate}: {r.rate:.1%}' for r in T.itertuples()))


# ======================================================================================= E3
def E3():
    """Analytic steady-state XOR conditions vs simulation; overlays on the phase diagram."""
    p = m.Params(); E = p.E_L
    f = f'{R}/parameter_sweep_fine_results.csv'
    if os.path.exists(f):
        S = pd.read_csv(f)
    else:
        gsv_, gcv_ = np.linspace(0, 50, 51), np.linspace(1, 6, 31)
        S = pd.DataFrame([(c, s_, m.classify(p.with_(g_shunt_max=s_, g_c=c))[0]) for c in gcv_ for s_ in gsv_], columns=['g_c', 'g_shunt_max', 'function'])
    gsv = np.sort(S.g_shunt_max.unique()); gcv = np.sort(S.g_c.unique())
    Z = np.zeros((len(gcv), len(gsv)), bool)
    for r in S.itertuples():
        Z[np.searchsorted(gcv, r.g_c), np.searchsorted(gsv, r.g_shunt_max)] = (r.function == 'XOR')
    GS, GC = np.meshgrid(gsv, gcv)
    sig = lambda z: 1.0 / (1.0 + np.exp(-z))
    vd = E / (1 + p.g_exc); v1 = vd - E; v2 = 2 * v1
    g1 = GS * sig((v1 - (p.v_shunt_th - E)) / p.v_shunt_slope); g2 = GS * sig((v2 - (p.v_shunt_th - E)) / p.v_shunt_slope)
    Vs1 = (E + GC * (vd + E) + g1 * p.E_shunt) / (1 + 2 * GC + g1)
    Vs2 = (E + GC * (2 * vd) + g2 * p.E_shunt) / (1 + 2 * GC + g2)
    M1 = Vs1 - p.V_th; M2 = p.V_th - Vs2
    pred = (M1 > 0) & (M2 > 0)
    tp = int((pred & Z).sum()); fp = int((pred & ~Z).sum()); fn = int((~pred & Z).sum()); tn = int((~pred & ~Z).sum())
    pd.DataFrame([dict(true_pos=tp, false_pos=fp, false_neg=fn, true_neg=tn, agreement=(tp + tn) / Z.size,
                       note='steady-state prediction: single input fires (Vs1_ss>V_th) AND double input silent (Vs2_ss<V_th)')]).to_csv(f'{R}/E3_analytic_vs_simulation.csv', index=False)
    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    ax.imshow(Z, origin='lower', aspect='auto', cmap='Blues', extent=[gsv[0], gsv[-1], gcv[0], gcv[-1]])
    ax.contour(GS, GC, M1, levels=[0], colors='red', linestyles='--'); ax.contour(GS, GC, M2, levels=[0], colors='orange', linestyles=':')
    ax.set_xlabel('g_shunt_max (x leak)'); ax.set_ylabel('g_c (x leak)')
    ax.set_title('blue = simulated XOR; red dashed: single-input fires (steady state); orange dotted: double-input silent (steady state)', fontsize=6)
    savefig('fig_E3_analytic_boundaries')
    # (v_shunt_th, g_exc) plane against the analytic gate window  v1 < th - E_L < v2
    thv = np.linspace(-40, 20, 31 if QUICK else 61); gev = np.linspace(0.5, 4.0, 21 if QUICK else 36)
    Z2 = np.array([[m.classify(p.with_(g_exc=g, v_shunt_th=t))[0] == 'XOR' for t in thv] for g in gev])
    lo = np.array([m.gate_window(g, E)[0] for g in gev]); hi = np.array([m.gate_window(g, E)[1] for g in gev])
    inwin = np.array([[lo[i] < t < hi[i] for t in thv] for i in range(len(gev))])
    pd.DataFrame([dict(sim_xor_cells=int(Z2.sum()), window_cells=int(inwin.sum()), xor_inside_window=int((Z2 & inwin).sum()), xor_outside_window=int((Z2 & ~inwin).sum()),
                       window_not_xor=int((inwin & ~Z2).sum()))]).to_csv(f'{R}/E3_gate_window_vs_simulation.csv', index=False)
    fig, ax = plt.subplots(figsize=(5.5, 4))
    ax.imshow(Z2, origin='lower', aspect='auto', cmap='Blues', extent=[thv[0], thv[-1], gev[0], gev[-1]])
    ax.plot(lo, gev, 'r--', label='window lower edge'); ax.plot(hi, gev, 'r-', label='window upper edge'); ax.legend(fontsize=7)
    ax.set_xlabel('v_shunt_th (mV)'); ax.set_ylabel('g_exc (x leak)'); savefig('fig_E3_gate_window')
    logline(f'E3 done: steady-state prediction agrees with simulation on {(tp+tn)/Z.size:.1%} of cells (TP {tp}, FP {fp}, FN {fn}); window check in second CSV')


# ======================================================================================= E4
def E4():
    """Sobol global sensitivity (Saltelli/Jansen estimators) on (a) a continuous margin score and (b) the XOR indicator."""
    from scipy.stats import qmc
    names = ['g_exc', 'g_shunt_max', 'g_c', 'v_shunt_th', 'v_shunt_slope', 'E_L', 'V_th', 'tau']
    lo = np.array([0.9, 28, 2.6, -20, 2, -68, -53, 7]); hi = np.array([1.7, 52, 4.8, 0, 6, -62, -47, 13]); D = len(names)
    Nlog = 7 if QUICK else 10
    pts = qmc.Sobol(d=2 * D, scramble=True, seed=123).random_base2(m=Nlog)
    A = lo + pts[:, :D] * (hi - lo); B = lo + pts[:, D:] * (hi - lo); N = A.shape[0]

    def mk(x):
        d = dict(zip(names, x))
        return m.Params(g_exc=d['g_exc'], g_shunt_max=d['g_shunt_max'], g_c=d['g_c'], v_shunt_th=d['v_shunt_th'], v_shunt_slope=d['v_shunt_slope'],
                        E_L=d['E_L'], E_shunt=d['E_L'], V_th=d['V_th'], tau_d=d['tau'], tau_s=d['tau'])

    def f(X):
        sc = np.empty(len(X)); xr = np.empty(len(X))
        for i, x in enumerate(X):
            p = mk(x)
            pk1 = m.simulate(1, 0, p, spiking=False)['peak']; pk2 = m.simulate(1, 1, p, spiking=False)['peak']
            sc[i] = np.clip(min(pk1 - p.V_th, p.V_th - pk2), -10, 10)
            xr[i] = 1.0 if m.classify(p)[0] == 'XOR' else 0.0
        return sc, xr
    fA, xA = f(A); fB, xB = f(B)
    rows = []
    rng = np.random.default_rng(5)
    for j, nm in enumerate(names):
        ABj = A.copy(); ABj[:, j] = B[:, j]; fAB, xAB = f(ABj)
        for label, (a_, b_, ab_) in {'margin_score': (fA, fB, fAB), 'xor_indicator': (xA, xB, xAB)}.items():
            var = np.var(np.concatenate([a_, b_]))
            s1 = np.mean(b_ * (ab_ - a_)) / var if var > 0 else np.nan
            st = 0.5 * np.mean((a_ - ab_) ** 2) / var if var > 0 else np.nan
            bs1, bst = [], []
            for _ in range(200):
                ix = rng.integers(0, N, N); v_ = np.var(np.concatenate([a_[ix], b_[ix]]))
                if v_ > 0:
                    bs1.append(np.mean(b_[ix] * (ab_[ix] - a_[ix])) / v_); bst.append(0.5 * np.mean((a_[ix] - ab_[ix]) ** 2) / v_)
            rows.append(dict(output=label, param=nm, S1=s1, S1_lo=np.percentile(bs1, 2.5) if bs1 else np.nan, S1_hi=np.percentile(bs1, 97.5) if bs1 else np.nan,
                             ST=st, ST_lo=np.percentile(bst, 2.5) if bst else np.nan, ST_hi=np.percentile(bst, 97.5) if bst else np.nan))
    S = pd.DataFrame(rows); S.to_csv(f'{R}/E4_sobol_indices.csv', index=False)
    pd.DataFrame(dict(param=names, low=lo, high=hi)).to_csv(f'{R}/E4_sobol_ranges.csv', index=False)
    print(S.round(3).to_string())
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    for k, out in enumerate(['margin_score', 'xor_indicator']):
        g = S[S.output == out]; x = np.arange(D)
        ax[k].bar(x - 0.2, g.S1, 0.4, label='S1 (first order)'); ax[k].bar(x + 0.2, g.ST, 0.4, label='ST (total)')
        ax[k].set_xticks(x); ax[k].set_xticklabels(g.param, rotation=45, fontsize=7); ax[k].set_title(out, fontsize=8)
    ax[0].legend(fontsize=7); savefig('fig_E4_sobol')
    logline(f'E4 done: N={N} base samples, {D} parameters, XOR fraction in sampled box {np.mean(np.concatenate([xA,xB])):.1%}')


# ======================================================================================= E5
def E5():
    """Equal-conditions comparison: same initial boxes, same evaluation (XOR, voltage margins, onset-jitter robustness), 30 seeds."""
    n = 6 if QUICK else 30
    ge_t, gs_t = m.get_btsp_targets()
    tasks = []; off = 50000
    for bname, box in [('boxA', BOXA), ('boxC', BOXC)]:
        for bn, bnd in [('origBounds', BND_O), ('wideBounds', BND_W)]:
            for s in range(n):
                tasks.append(('gradual', f'gradual|{bname}|{bn}', (f'gradual|{bname}|{bn}', off + s, box, bnd)))
                tasks.append(('hebb', f'covHebb|{bname}|{bn}', (f'covHebb|{bname}|{bn}', off + s, 'cov', 0.02, 1.0, 150, box, bnd)))
        for sg in [0.0, 1.0]:
            for s in range(n):
                tasks.append(('btsp', f'btsp(sigma={sg})|{bname}', (f'btsp(sigma={sg})|{bname}', off + s, box, sg, ge_t, gs_t)))
    def run(kind, fn):
        ts = [t[2] for t in tasks if t[0] == kind]
        return pmap(fn, ts, 2)
    res = run('gradual', w.gradual_worker) + run('hebb', w.hebb_worker) + run('btsp', w.btsp_worker)
    D = pd.DataFrame(res); D.to_csv(f'{R}/E5_equal_conditions_runs.csv', index=False)
    rows = []
    for lab, g in D.groupby('label'):
        k = int(g.xor.sum()); lo, hi = cp(k, len(g))
        x = g[g.xor == 1]
        rows.append(dict(label=lab, n=len(g), xor=k, rate=k / len(g), cp_lo=lo, cp_hi=hi, mean_g_exc=g.g_exc.mean(), mean_g_shunt=g.g_shunt_max.mean(),
                         frac_at_bound=g.at_bound.mean() if 'at_bound' in g else np.nan, mean_margin_fire=x.margin_fire_mV.mean() if len(x) else np.nan,
                         mean_margin_silent=x.margin_silent_mV.mean() if len(x) else np.nan, mean_onset_jitter_ok=x.onset_jitter_ok.mean() if len(x) else np.nan))
    S = pd.DataFrame(rows); S.to_csv(f'{R}/E5_equal_conditions_summary.csv', index=False); print(S.round(3).to_string())
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.bar(S.label, S.rate * 100, yerr=[(S.rate - S.cp_lo) * 100, (S.cp_hi - S.rate) * 100], capsize=2)
    ax.set_ylabel('% reaching XOR'); ax.tick_params(axis='x', rotation=70, labelsize=6); savefig('fig_E5_equal_conditions')
    logline(f'E5 done: {len(D)} runs; errors={int((D.get("error", pd.Series([""])) != "").sum()) if "error" in D else 0}')


# ======================================================================================= E6
def ode_spikes(x1, x2, p):
    """Independent implementation: scipy solve_ivp (RK45, tight tolerances) with a terminal spike event; refractory handled by
    integrating the branches with the soma clamped at V_reset for (tau_ref - dt) ms, which matches the fixed-step code's clamp."""
    from scipy.integrate import solve_ivp
    EL = p.E_L
    def rhs(t, y, clamp):
        a, b, s = y
        z = -((a - EL) + (b - EL) - (p.v_shunt_th - EL)) / p.v_shunt_slope
        gsh = 0.0 if z > 700 else p.g_shunt_max / (1.0 + math.exp(z))
        da = (-(a - EL) + p.g_exc * x1 * (p.E_syn - a)) / p.tau_d
        db = (-(b - EL) + p.g_exc * x2 * (p.E_syn - b)) / p.tau_d
        ds = 0.0 if clamp else (-(s - EL) + p.g_c * ((a - s) + (b - s)) - gsh * (s - p.E_shunt)) / p.tau_s
        return [da, db, ds]
    def ev(t, y, clamp): return y[2] - p.V_th
    ev.terminal = True; ev.direction = 1
    t = 0.0; y = [EL, EL, EL]; spikes = []
    while t < p.T - 1e-9:
        sol = solve_ivp(rhs, (t, p.T), y, args=(False,), events=ev, method='RK45', rtol=1e-9, atol=1e-9)
        if sol.status != 1: break
        te = float(sol.t_events[0][0]); ye = sol.y_events[0][0]; spikes.append(te)
        t_end = min(te + p.tau_ref - p.dt, p.T)
        if t_end > te:
            s2 = solve_ivp(rhs, (te, t_end), [ye[0], ye[1], p.V_reset], args=(True,), method='RK45', rtol=1e-9, atol=1e-9)
            y = [s2.y[0, -1], s2.y[1, -1], p.V_reset]
        else:
            y = [ye[0], ye[1], p.V_reset]
        t = t_end
    return spikes


def E6():
    rows = []
    def compare(tag, p):
        for x1, x2 in m.PATTERNS:
            fx = m.simulate(x1, x2, p)['spike_times']; od = ode_spikes(x1, x2, p)
            n = min(len(fx), len(od))
            rows.append(dict(case=tag, x1=x1, x2=x2, n_fixed_step=len(fx), n_ode=len(od), count_equal=int(len(fx) == len(od)),
                             mean_abs_spike_time_diff_ms=float(np.mean(np.abs(np.array(fx[:n]) - np.array(od[:n])))) if n else np.nan))
    compare('default', m.Params())
    ge_t, gs_t = m.get_btsp_targets(); compare('BTSP target', m.Params(g_exc=ge_t, g_shunt_max=gs_t))
    E, tau, V = allen_medians(); compare('Allen median corrected', m.allen_params(E, tau, V, g_exc=15.0, g_c=12.0, g_shunt_max=60.0, v_shunt_th=m.derived_v_shunt_th(15.0, E), T=200.0))
    stride = 3 if QUICK else 1
    gs = np.linspace(0, 50, 26)[::stride]; gc = np.linspace(1, 6, 16)[::stride]; agree = 0; tot = 0; diffs = []
    for c in gc:
        for s_ in gs:
            p = m.Params(g_shunt_max=float(s_), g_c=float(c))
            f_ = m.classify(p)[1]
            o_ = tuple(int(len(ode_spikes(x1, x2, p)) > 0) for x1, x2 in m.PATTERNS)
            tot += 1; agree += (tuple(f_) == o_)
            if tuple(f_) != o_: diffs.append(dict(case='grid_mismatch', g_shunt_max=s_, g_c=c, fixed_step=str(f_), ode=str(o_)))
    D = pd.DataFrame(rows); D.to_csv(f'{R}/E6_independent_solver_checks.csv', index=False); print(D.round(3).to_string())
    pd.DataFrame(diffs if diffs else [dict(case='none', note='no mismatches')]).to_csv(f'{R}/E6_grid_mismatches.csv', index=False)
    logline(f'E6 done: truth-table agreement on {agree}/{tot} grid cells between fixed-step RK4 and adaptive ODE solver; spike-count equal in {int(D.count_equal.sum())}/{len(D)} named cases')


# ======================================================================================= E7
def sim_noisy(x1, x2, p, rng, kind, level, tau_noise=5.0, tau_syn=2.0):
    """Branch conductances multiplied by a fluctuating factor. kind='ou': factor=max(0,1+n), n an OU process with stationary SD=level (tau_noise ms).
    kind='shot': factor = filtered Poisson train with mean 1 (rate `level` events/ms, synaptic time constant tau_syn). Piecewise-constant factor within a step."""
    EL, Es, Esh = p.E_L, p.E_syn, p.E_shunt
    shift = p.v_shunt_th - EL
    def deriv(y, ga, gb):
        a, b, s = y
        z = -((a - EL) + (b - EL) - shift) / p.v_shunt_slope
        gsh = 0.0 if z > 700 else p.g_shunt_max / (1.0 + math.exp(z))
        return ((-(a - EL) + ga * (Es - a)) / p.tau_d, (-(b - EL) + gb * (Es - b)) / p.tau_d,
                (-(s - EL) + p.g_c * ((a - s) + (b - s)) - gsh * (s - Esh)) / p.tau_s)
    n = int(round(p.T / p.dt)); h = p.dt
    y = (EL, EL, EL); refr = 0.0; spikes = 0
    n1 = rng.normal(0, level) if kind == 'ou' else 0.0; n2 = rng.normal(0, level) if kind == 'ou' else 0.0
    s1 = s2 = 1.0
    for _ in range(n):
        if kind == 'ou':
            sd = level * math.sqrt(2 * h / tau_noise)
            n1 += -n1 / tau_noise * h + sd * rng.normal(); n2 += -n2 / tau_noise * h + sd * rng.normal()
            f1, f2 = max(0.0, 1 + n1), max(0.0, 1 + n2)
        elif kind == 'shot':
            jump = 1.0 / (level * tau_syn)
            s1 += -s1 / tau_syn * h + rng.poisson(level * h) * jump; s2 += -s2 / tau_syn * h + rng.poisson(level * h) * jump
            f1, f2 = s1, s2
        else:
            f1 = f2 = 1.0
        ga, gb = p.g_exc * x1 * f1, p.g_exc * x2 * f2
        k1 = deriv(y, ga, gb); k2 = deriv(tuple(y[i] + 0.5 * h * k1[i] for i in range(3)), ga, gb)
        k3 = deriv(tuple(y[i] + 0.5 * h * k2[i] for i in range(3)), ga, gb); k4 = deriv(tuple(y[i] + h * k3[i] for i in range(3)), ga, gb)
        y = tuple(y[i] + (h / 6.0) * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]) for i in range(3))
        s = y[2]
        if refr > 0.0: s = p.V_reset; refr -= h
        elif s >= p.V_th: spikes += 1; s = p.V_reset; refr = p.tau_ref - h
        y = (y[0], y[1], s)
    return spikes


def E7():
    n = 20 if QUICK else 100
    E, tau, V = allen_medians()
    cfgs = {'default': m.Params(), 'gradual final (1.6,50)': m.Params(g_exc=1.6, g_shunt_max=50.0), 'BTSP target (1.2873,35.2)': m.Params(g_exc=1.2873, g_shunt_max=35.2),
            'Allen median corrected': m.allen_params(E, tau, V, g_exc=15.0, g_c=12.0, g_shunt_max=60.0, v_shunt_th=m.derived_v_shunt_th(15.0, E), T=200.0)}
    levels = {'ou': [0.0, 0.05, 0.1, 0.2, 0.3, 0.5], 'shot': [50.0, 20.0, 10.0, 5.0, 2.0, 1.0]}
    rows = []
    for cname, p in cfgs.items():
        nn = max(10, n // 3) if 'Allen' in cname else n
        for kind, lv in levels.items():
            for L in lv:
                rng = np.random.default_rng(int(1000 + 17 * L + (1 if kind == 'shot' else 0)))
                ok = 0; pat_ok = np.zeros(4)
                for _ in range(nn):
                    good = True
                    for j, (x1, x2) in enumerate(m.PATTERNS):
                        c = sim_noisy(x1, x2, p, rng, kind, L) > 0
                        r_ = (c == (x1 != x2)); pat_ok[j] += r_; good &= r_
                    ok += good
                rel_sd = L if kind == 'ou' else 1.0 / math.sqrt(L * 2.0)
                lo, hi = cp(ok, nn)
                rows.append(dict(config=cname, noise=kind, level=L, relative_sd=rel_sd, n=nn, all4_correct=ok, rate=ok / nn, cp_lo=lo, cp_hi=hi,
                                 acc_00=pat_ok[0] / nn, acc_10=pat_ok[1] / nn, acc_01=pat_ok[2] / nn, acc_11=pat_ok[3] / nn))
    D = pd.DataFrame(rows); D.to_csv(f'{R}/E7_noisy_input.csv', index=False)
    print(D[['config', 'noise', 'relative_sd', 'rate']].round(3).to_string())
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    for k, kind in enumerate(['ou', 'shot']):
        for cname, g in D[D.noise == kind].groupby('config', sort=False):
            g = g.sort_values('relative_sd'); ax[k].plot(g.relative_sd, g.rate * 100, marker='o', label=cname)
        ax[k].set_xlabel('relative SD of input conductance'); ax[k].set_ylabel('% trials with full XOR table correct'); ax[k].set_title(kind, fontsize=8)
    ax[0].legend(fontsize=6); savefig('fig_E7_noisy_input')
    logline('E7 done.')


# ======================================================================================= X1
def sim_multi(xs, p, site):
    N = len(xs); EL, Es, Esh = p.E_L, p.E_syn, p.E_shunt; shift = p.v_shunt_th - EL
    def deriv(y):
        a = y[:N]; s = y[N]
        z = -(sum(ai - EL for ai in a) - shift) / p.v_shunt_slope
        gsh = 0.0 if z > 700 else p.g_shunt_max / (1.0 + math.exp(z))
        da = [(-(a[i] - EL) + p.g_exc * xs[i] * (Es - a[i]) - (gsh * (a[i] - Esh) if site == 'dendrite' else 0.0)) / p.tau_d for i in range(N)]
        ds = (-(s - EL) + p.g_c * sum(a[i] - s for i in range(N)) - (0.0 if site == 'dendrite' else gsh * (s - Esh))) / p.tau_s
        return da + [ds]
    h = p.dt; y = [EL] * (N + 1); refr = 0.0; sp = 0
    for _ in range(int(round(p.T / h))):
        k1 = deriv(y); k2 = deriv([y[i] + 0.5 * h * k1[i] for i in range(N + 1)])
        k3 = deriv([y[i] + 0.5 * h * k2[i] for i in range(N + 1)]); k4 = deriv([y[i] + h * k3[i] for i in range(N + 1)])
        y = [y[i] + (h / 6.0) * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]) for i in range(N + 1)]
        if refr > 0.0: y[N] = p.V_reset; refr -= h
        elif y[N] >= p.V_th: sp += 1; y[N] = p.V_reset; refr = p.tau_ref - h
    return sp


def X1():
    """Generalised task on N branches: fire iff EXACTLY ONE input is active. Shunt gated by total branch depolarisation; somatic vs branch shunt."""
    import itertools
    rng = np.random.default_rng(77); nS = 100 if QUICK else 800; rows = []
    for N in (2, 3, 4):
        pats = list(itertools.product([0, 1], repeat=N))
        draws = [dict(g_exc=rng.uniform(0.5, 4), g_shunt_max=rng.uniform(0, 100), g_c=rng.uniform(0.3, 5), v_shunt_th=rng.uniform(-45, 60), v_shunt_slope=rng.uniform(1, 10)) for _ in range(nS)]
        for site in ('soma', 'dendrite'):
            ok = 0; ex = None
            for d in draws:
                p = m.Params(**d)
                if all((sim_multi(list(x), p, site) > 0) == (sum(x) == 1) for x in pats):
                    ok += 1; ex = ex or d
            lo, hi = cp(ok, nS)
            rows.append(dict(n_branches=N, shunt_site=site, n_draws=nS, n_success=ok, rate=ok / nS, cp_lo=lo, cp_hi=hi, example=str(ex)))
            print(rows[-1], flush=True)
    D = pd.DataFrame(rows); D.to_csv(f'{R}/X1_multibranch.csv', index=False); logline('X1 done.')


# ======================================================================================= X2
def X2():
    a = pd.read_csv(ALLEN)
    open(f'{R}/X2_allen_columns.txt', 'w').write('\n'.join(f'{c}\t{a[c].dtype}\t{a[c].nunique()}' for c in a.columns))
    fix = pd.read_csv(f'{R}/corrected_model_results.csv') if os.path.exists(f'{R}/corrected_model_results.csv') else None
    tun = pd.read_csv(f'{R}/per_neuron_tuned_search.csv') if os.path.exists(f'{R}/per_neuron_tuned_search.csv') else None
    df = a.copy()
    if fix is not None:
        f = fix[fix.rule == 'derived_th'].set_index('neuron'); df['fixed_xor'] = f.xor.reindex(df.index).values
    if tun is not None:
        t = tun.set_index('index'); df['tuned_found'] = t.found.reindex(df.index).values; df['tuned_g_exc'] = t.g_exc.reindex(df.index).values
    cats = [c for c in a.columns if ((not pd.api.types.is_numeric_dtype(a[c])) or 'layer' in c.lower() or 'dendrite' in c.lower() or 'area' in c.lower() or 'sex' in c.lower()) and 2 <= a[c].nunique() <= 15]
    from scipy.stats import chi2_contingency, spearmanr
    rows = []
    for c in cats:
        for key in [k for k in ('fixed_xor', 'tuned_found') if k in df]:
            tab = df.groupby(c)[key].agg(['count', 'sum'])
            for g, r in tab.iterrows():
                rows.append(dict(column=c, group=g, outcome=key, n=int(r['count']), n_xor=int(r['sum']), rate=r['sum'] / r['count'] if r['count'] else np.nan))
            big = tab[tab['count'] >= 8]
            if len(big) >= 2:
                ct = np.array([big['sum'].values, (big['count'] - big['sum']).values]); p_ = chi2_contingency(ct)[1]
                rows.append(dict(column=c, group='(chi-square across groups n>=8)', outcome=key, n=int(big['count'].sum()), n_xor=int(big['sum'].sum()), rate=np.nan, p_value=p_))
    out = pd.DataFrame(rows) if rows else pd.DataFrame([dict(note='no categorical columns detected; see X2_allen_columns.txt')])
    out.to_csv(f'{R}/X2_allen_stratified.csv', index=False)
    cor = []
    if 'tuned_g_exc' in df:
        for c in ['threshold_v_long_square', 'vrest', 'tau', 'ri']:
            if c in df:
                v = df[[c, 'tuned_g_exc']].dropna()
                if len(v) > 10: rr = spearmanr(v[c], v.tuned_g_exc); cor.append(dict(feature=c, spearman_rho=rr[0], p=rr[1], n=len(v)))
    pd.DataFrame(cor if cor else [dict(note='no correlations computed')]).to_csv(f'{R}/X2_correlations_with_required_g_exc.csv', index=False)
    logline(f'X2 done: categorical columns analysed: {cats}')


# ======================================================================================= X3
def X3_run(seed, sigma, bounds, k0, n_trials):
    rng = np.random.default_rng(seed)
    ge = rng.uniform(0.9, 1.6); gs = rng.uniform(0.0, 10.0); first = np.nan
    for t in range(n_trials):
        x = m.PATTERNS[int(rng.integers(4))]
        fired = m.simulate(x[0], x[1], m.Params(g_exc=ge, g_shunt_max=gs))['n_spikes'] > 0
        target = (x[0] != x[1])
        if fired == target: continue                                  # no plateau when output is correct (error-gated)
        d1 = rng.normal(0, sigma) if sigma > 0 else 0.0; d2 = rng.normal(0, sigma) if sigma > 0 else 0.0
        k = k0 * float(np.clip((m.btsp_kernel(d1) + m.btsp_kernel(d2)) / 2.0, 0, 1))
        if target and not fired: ge += k * (bounds[0][1] - ge)       # miss -> potentiate excitatory weight toward its bound
        if (not target) and fired: gs += k * (bounds[1][1] - gs)     # false alarm -> potentiate shunt toward its bound
        if np.isnan(first) and t % 5 == 0 and m.classify(m.Params(g_exc=ge, g_shunt_max=gs))[0] == 'XOR': first = t
    fn = m.classify(m.Params(g_exc=ge, g_shunt_max=gs))[0]
    return dict(seed=seed, sigma=sigma, k0=k0, g_exc=ge, g_shunt_max=gs, function=fn, xor=int(fn == 'XOR'), first_xor_trial=first)


def X3():
    """Error-gated plateau BTSP-style rule: no pre-computed target, but potentiation direction/bounds are still designed (labelled as such)."""
    n = 12 if QUICK else 40; nt = 80 if QUICK else 120; rows = []
    for bname, bnd in [('origBounds', BND_O), ('wideBounds', BND_W)]:
        for sg in [0, 0.5, 1, 2, 3]:
            for s in range(n): rows.append(dict(bounds=bname, **X3_run(800 + s, sg, bnd, 0.5, nt)))
        for k0 in [0.1, 0.25, 1.0]:
            for s in range(n): rows.append(dict(bounds=bname, **X3_run(900 + s, 0.0, bnd, k0, nt)))
    D = pd.DataFrame(rows); D.to_csv(f'{R}/X3_error_gated_btsp_runs.csv', index=False)
    S = D.groupby(['bounds', 'sigma', 'k0']).agg(n=('xor', 'size'), xor=('xor', 'sum'), median_first_xor_trial=('first_xor_trial', 'median'), mean_g_exc=('g_exc', 'mean'), mean_g_shunt=('g_shunt_max', 'mean')).reset_index()
    S['rate'] = S.xor / S.n; S.to_csv(f'{R}/X3_error_gated_btsp_summary.csv', index=False); print(S.round(3).to_string())
    logline('X3 done.')


# ======================================================================================= X4
def X4():
    n = 8 if QUICK else 30; tasks = []
    for sett, (init, bnd) in {'origBox+origBounds': (BOXA, BND_O), 'wideBox+wideBounds': (BOXC, BND_W)}.items():
        for mode in ['cov', 'plain', 'anti', 'gatefree']:
            for sc in [1.0, 4.0]:
                for s in range(n):
                    tasks.append((f'{mode}|{sett}|lr x{sc}', 60000 + s, mode, 0.02 * sc, 1.0 * sc, 150, init, bnd))
    D = pd.DataFrame(pmap(w.hebb_worker, tasks, 2)); D.to_csv(f'{R}/X4_hebbian_runs.csv', index=False)
    rows = []
    for lab, g in D.groupby('label'):
        k = int(g.xor.sum()); lo, hi = cp(k, len(g)); x = g[g.xor == 1]
        rows.append(dict(label=lab, n=len(g), xor=k, rate=k / len(g), cp_lo=lo, cp_hi=hi, frac_at_bound=g.at_bound.mean(), mean_onset_jitter_ok=x.onset_jitter_ok.mean() if len(x) else np.nan,
                         mean_g_exc=g.g_exc.mean(), mean_g_shunt=g.g_shunt_max.mean()))
    S = pd.DataFrame(rows); S.to_csv(f'{R}/X4_hebbian_summary.csv', index=False); print(S.round(3).to_string()); logline('X4 done.')


# ======================================================================================= X5
def X5():
    """Hodgkin-Huxley-type (unit-scaled) active soma. EXPLORATORY: not a full conductance-based neuron model."""
    base = m.Params()
    rows = []
    for dt in ([0.05] if QUICK else [0.05, 0.025]):
        nm, out = w.hh_classify(base, dt=dt); rows.append(dict(test='default parameters', dt=dt, function=nm, outputs=str(out)))
    rng = np.random.default_rng(404); N = 40 if QUICK else 300
    draws = [dict(g_exc=float(rng.uniform(0.5, 4)), g_shunt_max=float(rng.uniform(0, 80)), g_c=float(rng.uniform(0.5, 8)), v_shunt_th=float(rng.uniform(-45, 45)), v_shunt_slope=float(rng.uniform(1, 10))) for _ in range(N)]
    R_hh = pmap(w.hh_worker, [(d, 0.05) for d in draws], 2)
    lif = [m.classify(m.Params(**d))[0] for d in draws]
    D = pd.DataFrame(R_hh); D['lif_function_same_draw'] = lif; D.to_csv(f'{R}/X5_hh_random_search.csv', index=False)
    nx = int((D.function == 'XOR').sum()); lo, hi = cp(nx, len(D)); lx = sum(1 for f in lif if f == 'XOR')
    both = int(((D.function == 'XOR') & (D.lif_function_same_draw == 'XOR')).sum())
    # dt convergence for the first HH-XOR draw (if any)
    first = D[D.function == 'XOR'].head(1)
    if len(first):
        pk = {c: first[c].iloc[0] for c in ['g_exc', 'g_shunt_max', 'g_c', 'v_shunt_th', 'v_shunt_slope']}
        rows.append(dict(test='first HH-XOR draw re-run at dt=0.025', dt=0.025, function=w.hh_classify(m.Params(**pk), dt=0.025)[0], outputs=str(pk)))
    pd.DataFrame(rows).to_csv(f'{R}/X5_hh_checks.csv', index=False)
    logline(f'X5 done: HH-type soma XOR fraction {nx}/{len(D)} ({nx/len(D):.1%}, CP95 {lo:.3f}-{hi:.3f}); LIF on same draws {lx}/{len(D)}; both XOR {both}; errors={int((D.error!="").sum())}')


EXPS = dict(E1=E1, E2=E2, E3=E3, E4=E4, E5=E5, E6=E6, E7=E7, X1=X1, X2=X2, X3=X3, X4=X4, X5=X5)

if __name__ == '__main__':
    want = [a for a in sys.argv[1:] if not a.startswith('--')] or ['ALL']
    names = list(EXPS) if 'ALL' in want else want
    for nm in names:
        if nm not in EXPS: print('unknown experiment', nm); continue
        logline(f'--- {nm} start (quick={QUICK})')
        try:
            EXPS[nm]()
        except Exception as e:
            logline(f'{nm} FAILED: {e!r}\n' + traceback.format_exc()[-1500:])
