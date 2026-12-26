"""phase10_workers.py -- top-level worker functions (importable by multiprocessing 'spawn' children on Windows).
Contains NO analysis code that runs at import time.

Module in src/; imported by the scripts, not run directly.
Produces: nothing directly (supports the analyses in scripts/).
"""
import math
import numpy as np
import dendritic_xor_model as m


# ------------------------------------------------------------------------------------------------ shared helpers
def eval_onset_jitter(p, sd, n, seed):
    """Fraction of trials in which the full XOR truth table is still correct when each input's onset is delayed by |N(0, sd)| ms."""
    rng = np.random.default_rng(seed)
    ok = 0
    for _ in range(n):
        o1, o2 = abs(rng.normal(0, sd)), abs(rng.normal(0, sd))
        good = True
        for x1, x2 in m.PATTERNS:
            good &= ((m.simulate(x1, x2, p, onset1=o1, onset2=o2)['n_spikes'] > 0) == (x1 != x2))
            if not good:
                break
        ok += good
    return ok / n


def passive_margins(p):
    """(single-input margin above V_th, double-input margin below V_th) in mV from passive peaks. >0 means safe."""
    pk1 = m.simulate(1, 0, p, spiking=False)['peak']
    pk2 = m.simulate(1, 1, p, spiking=False)['peak']
    return pk1 - p.V_th, p.V_th - pk2


# ------------------------------------------------------------------------------------------------ E1: minimal conductance cap
GE = [1.0, 2.0, 3.0, 5.0, 8.0, 12.0, 20.0, 40.0]
GC = [1.0, 3.0, 6.0, 12.0, 24.0, 48.0]
GS = [20.0, 60.0, 120.0]


def _ss_single(E, ge, gc):
    vd = E / (1.0 + ge)
    return (E + gc * (vd + E)) / (1.0 + 2.0 * gc)


def cap_search(args):
    """args=(idx,E_L,tau,V_th,T). Combos are visited in ascending order of max(g_exc,g_c) so the first XOR found gives the
    smallest 'conductance cap' (in units of the leak conductance) at which this neuron can compute XOR."""
    idx, E, tau, V, T = args
    out = dict(index=idx, E_L=E, tau=tau, V_th=V, ceiling_blocked=int(V > E / 2.0), found=0, cap_needed=math.nan,
               g_exc=math.nan, g_c=math.nan, g_shunt_max=math.nan, n_tried=0, error='')
    try:
        combos = sorted((max(ge, gc), ge, gc, gs) for ge in GE for gc in GC for gs in GS)
        tried = 0
        for cap, ge, gc, gs in combos:
            if _ss_single(E, ge, gc) < V - 1.0:
                continue
            p = m.allen_params(E, tau, V, g_exc=ge, g_c=gc, g_shunt_max=gs, v_shunt_th=m.derived_v_shunt_th(ge, E), T=T)
            tried += 1
            if m.classify(p)[0] == 'XOR':
                out.update(found=1, cap_needed=cap, g_exc=ge, g_c=gc, g_shunt_max=gs)
                break
        out['n_tried'] = tried
    except Exception as e:
        out['error'] = repr(e)
    return out


# ------------------------------------------------------------------------------------------------ E5 / X4: learning workers
def _evaluate_solution(ge, gs, jitter_sd=3.0, n_jit=15, seed=0):
    p = m.Params(g_exc=ge, g_shunt_max=gs)
    fn = m.classify(p)[0]
    mf, ms = passive_margins(p)
    jr = eval_onset_jitter(p, jitter_sd, n_jit, seed) if fn == 'XOR' else math.nan
    return dict(g_exc=ge, g_shunt_max=gs, function=fn, xor=int(fn == 'XOR'), margin_fire_mV=mf, margin_silent_mV=ms, onset_jitter_ok=jr)


def gradual_worker(args):
    """args=(label, seed, init, bounds)"""
    label, seed, init, bounds = args
    try:
        ge, gs, *_ = m.train_gradual(seed=seed, init=init, bounds=bounds)
        d = _evaluate_solution(ge, gs, seed=seed)
        d.update(label=label, seed=seed, at_bound=int(ge in tuple(bounds[0]) or gs in tuple(bounds[1])), error='')
        return d
    except Exception as e:
        return dict(label=label, seed=seed, error=repr(e), xor=0)


def btsp_worker(args):
    """args=(label, seed, init, sigma, ge_t, gs_t)"""
    label, seed, init, sigma, ge_t, gs_t = args
    try:
        rng = np.random.default_rng(seed)
        e0, s0 = rng.uniform(*init[0]), rng.uniform(*init[1])
        e1, s1, k = m.one_shot_btsp(e0, s0, ge_t, gs_t, sigma, seed=seed)
        d = _evaluate_solution(e1, s1, seed=seed)
        d.update(label=label, seed=seed, k=k, at_bound=0, error='')
        return d
    except Exception as e:
        return dict(label=label, seed=seed, error=repr(e), xor=0)


def hebb_worker(args):
    """Covariance-type local rules (no target). args=(label, seed, mode, eta_e, eta_s, epochs, init, bounds)
    mode: 'cov' (y-ybar), 'plain' (y), 'anti' (-(y-ybar)), 'gatefree' (shunt pre-term fixed at 1)."""
    label, seed, mode, eta_e, eta_s, epochs, init, bounds = args
    try:
        rng = np.random.default_rng(seed)
        ge = rng.uniform(*init[0]); gs = rng.uniform(*init[1])
        sign = -1.0 if mode == 'anti' else 1.0
        for _ in range(epochs):
            stats = []
            for (x1, x2) in m.PATTERNS:
                r = m.simulate(x1, x2, m.Params(g_exc=ge, g_shunt_max=gs, g_c=3.7), spiking=False, record=True)
                y = 1.0 / (1.0 + math.exp(-0.5 * (r['peak'] + 50.0)))
                gate = 1.0 if mode == 'gatefree' else (float(r['g_shunt'].max() / gs) if gs > 1e-9 else 0.0)
                stats.append(((x1 + x2) / 2.0, gate, y))
            ybar = 0.0 if mode == 'plain' else sum(s[2] for s in stats) / 4.0
            for pre_e, gate, y in stats:
                post = sign * (y - ybar)
                ge = float(np.clip(ge + eta_e * pre_e * post, *bounds[0]))
                gs = float(np.clip(gs + eta_s * gate * post, *bounds[1]))
        d = _evaluate_solution(ge, gs, seed=seed)
        d.update(label=label, seed=seed, mode=mode, at_bound=int(ge in tuple(bounds[0]) or gs in tuple(bounds[1])), error='')
        return d
    except Exception as e:
        return dict(label=label, seed=seed, mode=mode, error=repr(e), xor=0)


# ------------------------------------------------------------------------------------------------ X5: HH-type active soma
E_NA, E_K, E_LEAK_HH = 50.0, -77.0, -54.387


def _vtrap(x):
    return x / (1.0 - math.exp(-x)) if abs(x) > 1e-6 else 1.0 + x / 2.0


def _rates(V):
    am = _vtrap((V + 40.0) / 10.0)
    bm = 4.0 * math.exp(-(V + 65.0) / 18.0)
    ah = 0.07 * math.exp(-(V + 65.0) / 20.0)
    bh = 1.0 / (1.0 + math.exp(-(V + 35.0) / 10.0))
    an = 0.1 * _vtrap((V + 55.0) / 10.0)
    bn = 0.125 * math.exp(-(V + 65.0) / 80.0)
    return am, bm, ah, bh, an, bn


def hh_sim(x1, x2, p, gNa=400.0, gK=120.0, dt=0.05, T=None):
    """Two passive branches (as in the main model) + Hodgkin-Huxley-type Na/K soma. Conductances are in units of the soma
    leak conductance (HH: gNa=120, gK=36, gL=0.3 mS/cm2 -> 400 and 120 leak units). Soma tau = p.tau_s (an effective capacitance
    scaling relative to standard HH). Spikes = upward crossings of 0 mV (re-armed below -40 mV). EXPLORATORY unit-scaled variant."""
    T = p.T if T is None else T
    EL, Es, Esh = p.E_L, p.E_syn, p.E_shunt
    am, bm, ah, bh, an, bn = _rates(-65.0)
    mg, hg, ng = am / (am + bm), ah / (ah + bh), an / (an + bn)
    a = b = s = -65.0
    shift = p.v_shunt_th - EL
    n = int(round(T / dt)); h = dt
    armed = True; count = 0

    def deriv(y):
        a_, b_, s_, m_, h_, n_ = y
        vsum = (a_ - EL) + (b_ - EL)
        z = -(vsum - shift) / p.v_shunt_slope
        gsh = 0.0 if z > 700 else p.g_shunt_max / (1.0 + math.exp(z))
        da = (-(a_ - EL) + p.g_exc * x1 * (Es - a_)) / p.tau_d
        db = (-(b_ - EL) + p.g_exc * x2 * (Es - b_)) / p.tau_d
        ds = (-(s_ - E_LEAK_HH) - gNa * m_ ** 3 * h_ * (s_ - E_NA) - gK * n_ ** 4 * (s_ - E_K)
              + p.g_c * ((a_ - s_) + (b_ - s_)) - gsh * (s_ - Esh)) / p.tau_s
        am_, bm_, ah_, bh_, an_, bn_ = _rates(s_)
        return (da, db, ds, am_ * (1 - m_) - bm_ * m_, ah_ * (1 - h_) - bh_ * h_, an_ * (1 - n_) - bn_ * n_)

    y = (a, b, s, mg, hg, ng)
    for _ in range(n):
        k1 = deriv(y)
        k2 = deriv(tuple(y[i] + 0.5 * h * k1[i] for i in range(6)))
        k3 = deriv(tuple(y[i] + 0.5 * h * k2[i] for i in range(6)))
        k4 = deriv(tuple(y[i] + h * k3[i] for i in range(6)))
        y = tuple(y[i] + (h / 6.0) * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]) for i in range(6))
        if armed and y[2] > 0.0:
            count += 1; armed = False
        elif (not armed) and y[2] < -40.0:
            armed = True
    return count


def hh_classify(p, **kw):
    out = tuple(int(hh_sim(x1, x2, p, **kw) > 0) for x1, x2 in m.PATTERNS)
    for name, tt in m.TRUTH.items():
        if out == tt:
            return name, out
    return 'other', out


def hh_worker(args):
    """args=(param_dict, dt)"""
    pd_, dt = args
    try:
        p = m.Params(**pd_)
        nm, out = hh_classify(p, dt=dt)
        return dict(function=nm, outputs=str(out), error='', **pd_)
    except Exception as e:
        return dict(function='error', outputs='', error=repr(e), **pd_)
