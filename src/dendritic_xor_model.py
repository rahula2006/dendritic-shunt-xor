"""dendritic_xor_model.py -- revised, reusable implementation of the two-branch dendritic XOR model.

The ORIGINAL notebook code is preserved untouched in original/. `simulate()` with arch='structural',
shunt_site='soma' reproduces `simulate_structural` of the original exactly (verified in tests).

Architectures (arch):
  structural   : two passive branches, shunt gated by SUM of branch depolarisation (the submitted model)
  noshunt      : structural with g_shunt = 0 (ablation)
  product      : EXPLICIT-PRODUCT CONTROL, g_shunt = g_shunt_max * x1 * x2 (earlier model's idea; NOT the model)
  lumped       : single dendritic compartment receiving both inputs (point/single-compartment control)
Shunt site (shunt_site): 'soma' (original) or 'dendrite' (shunt conductance acts on both branches).
Conductances are dimensionless (units of the leak conductance); voltages in mV; times in ms.

Module in src/; imported by the scripts, not run directly.
Produces: nothing directly (supports the analyses in scripts/).
"""
import math
from dataclasses import dataclass, replace
import numpy as np

TRUTH = {'XOR': (0, 1, 1, 0), 'AND': (0, 0, 0, 1), 'OR': (0, 1, 1, 1)}
PATTERNS = ((0, 0), (1, 0), (0, 1), (1, 1))

@dataclass(frozen=True)
class Params:
    g_exc: float = 1.3
    g_shunt_max: float = 40.0
    g_c: float = 3.7
    T: float = 50.0
    E_L: float = -65.0
    E_syn: float = 0.0
    E_shunt: float = -65.0
    tau_d: float = 10.0
    tau_s: float = 10.0
    v_shunt_th: float = -10.0
    v_shunt_slope: float = 4.0
    V_th: float = -50.0
    V_reset: float = -65.0
    tau_ref: float = 2.0
    dt: float = 0.1
    def with_(self, **kw):
        return replace(self, **kw)

def allen_params(E_L, tau, V_th, **kw):
    """Parameter set with Allen-derived E_L, tau, V_th (E_shunt = E_L; V_reset left at -65 as in original)."""
    return Params(E_L=E_L, E_shunt=E_L, tau_d=tau, tau_s=tau, V_th=V_th, **kw)

def steady_vsum(g_exc, E_L, E_syn=0.0):
    """Eq.(5)-(6) generalised to E_syn: one-branch steady state and v_sum levels (arch=structural)."""
    vd = (E_L + g_exc * E_syn) / (1.0 + g_exc)
    v1 = vd - E_L
    return vd, v1, 2.0 * v1

def derived_v_shunt_th(g_exc, E_L, E_syn=0.0, frac=0.5):
    """Threshold placed at `frac` of the way between one- and two-branch levels (frac=0.5 = manuscript midpoint)."""
    _, v1, v2 = steady_vsum(g_exc, E_L, E_syn)
    return v1 + frac * (v2 - v1) + E_L

def gate_window(g_exc, E_L, E_syn=0.0):
    """Open interval for (v_shunt_th - E_L) that places the gate between 1- and 2-input levels."""
    _, v1, v2 = steady_vsum(g_exc, E_L, E_syn)
    return v1 + E_L, v2 + E_L  # in absolute v_shunt_th (mV)

def simulate(x1, x2, p: Params = Params(), arch='structural', shunt_site='soma',
             onset1=0.0, onset2=0.0, record=False, spiking=True, ge2_scale=1.0):
    """Fixed-step RK4 + LIF reset. Returns dict. Identical update order to the original code.
    onset1/onset2: time (ms) at which each input switches on (default 0 = original behaviour).
    spiking=False -> passive run (no reset), `peak` = max Vs (used by the gradual rule's smooth readout)."""
    EL, Es, Esh = p.E_L, p.E_syn, p.E_shunt
    ge, gs_max, gc = p.g_exc, p.g_shunt_max, p.g_c
    td, ts = p.tau_d, p.tau_s
    thr_shift = p.v_shunt_th - EL
    slope = p.v_shunt_slope
    exp = math.exp
    ge2 = ge * ge2_scale   # branch-2 excitatory conductance (asymmetry control; 1.0 = original)
    lumped = (arch == 'lumped')
    dend_shunt = (shunt_site == 'dendrite')

    def gate(vsum, xa, xb):
        if arch == 'noshunt':
            return 0.0
        if arch == 'product':
            return gs_max * xa * xb
        z = -(vsum - thr_shift) / slope
        if z > 700: return 0.0
        return gs_max / (1.0 + exp(z))

    def deriv(y, xa, xb):
        a, b, s = y
        if lumped:
            # one dendrite receives both inputs; v_sum defined as 2*(Vd-E_L) so gate scale matches 2 branches
            drive = ge * (xa + xb)
            gsh = gate(2.0 * (a - EL), xa, xb)
            da = (-(a - EL) + drive * (Es - a) - (gsh * (a - Esh) if dend_shunt else 0.0)) / td
            db = 0.0
            ds = (-(s - EL) + gc * 2.0 * (a - s) - (0.0 if dend_shunt else gsh * (s - Esh))) / ts
            return da, db, ds
        vsum = (a - EL) + (b - EL)
        gsh = gate(vsum, xa, xb)
        da = (-(a - EL) + ge * xa * (Es - a) - (gsh * (a - Esh) if dend_shunt else 0.0)) / td
        db = (-(b - EL) + ge2 * xb * (Es - b) - (gsh * (b - Esh) if dend_shunt else 0.0)) / td
        ds = (-(s - EL) + gc * ((a - s) + (b - s)) - (0.0 if dend_shunt else gsh * (s - Esh))) / ts
        return da, db, ds

    n = int(round(p.T / p.dt)); h = p.dt
    a = b = s = EL
    t = 0.0; refr = 0.0; spikes = []
    peak = s; raw_max = s
    if record:
        T_, A_, B_, S_, G_ = [0.0], [a], [b], [s], []
    for _ in range(n):
        xa = x1 if t >= onset1 else 0
        xb = x2 if t >= onset2 else 0
        y = (a, b, s)
        k1 = deriv(y, xa, xb)
        y2 = tuple(y[i] + 0.5 * h * k1[i] for i in range(3)); k2 = deriv(y2, xa, xb)
        y3 = tuple(y[i] + 0.5 * h * k2[i] for i in range(3)); k3 = deriv(y3, xa, xb)
        y4 = tuple(y[i] + h * k3[i] for i in range(3)); k4 = deriv(y4, xa, xb)
        a = a + (h / 6.0) * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
        b = b + (h / 6.0) * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
        s = s + (h / 6.0) * (k1[2] + 2 * k2[2] + 2 * k3[2] + k4[2])
        if s > raw_max: raw_max = s
        if spiking:
            if refr > 0.0:
                s = p.V_reset; refr -= h
            elif s >= p.V_th:
                spikes.append(t + h); s = p.V_reset; refr = p.tau_ref - h
        else:
            if s > peak: peak = s
        t += h
        if record:
            T_.append(t); A_.append(a); B_.append(b); S_.append(s)
            vs_ = (a - EL) + (b - EL) if not lumped else 2.0 * (a - EL)
            G_.append(gate(vs_, xa, xb))
    out = {'n_spikes': len(spikes), 'spike_times': spikes, 'peak': peak, 'max_vs_raw': raw_max}
    if record:
        out.update(t=np.array(T_), Vd1=np.array(A_), Vd2=np.array(B_), Vs=np.array(S_),
                   g_shunt=np.array([G_[0]] + G_), )
    return out

def truth_table(p=Params(), **kw):
    """Spike-count output for the 4 patterns: tuple of 0/1 and list of counts."""
    counts = [simulate(x1, x2, p, **kw)['n_spikes'] for x1, x2 in PATTERNS]
    return tuple(int(c > 0) for c in counts), counts

def classify(p=Params(), **kw):
    out, _ = truth_table(p, **kw)
    for name, tt in TRUTH.items():
        if out == tt:
            return name, out
    return 'other', out

def margins(p=Params(), **kw):
    """Voltage margins (mV): firing cases want max Vs >= V_th; silent cases want max Vs < V_th."""
    res = {}
    for x1, x2 in PATTERNS:
        r = simulate(x1, x2, p, **kw)
        res[(x1, x2)] = r['max_vs_raw'] - p.V_th if r['n_spikes'] == 0 else float('nan')
    return res

# ---------------------------- learning rules --------------------------------
def soft_output(x1, x2, p, beta=0.5, v_ref=-50.0, **kw):
    peak = simulate(x1, x2, p, spiking=False, **kw)['peak']
    return 1.0 / (1.0 + math.exp(-beta * (peak - v_ref)))   # original hard-codes v_ref=-50 mV (not p.V_th)

def train_gradual(n_epochs=150, eta=0.6, seed=0, g_c=3.7, targets=None, init=((1.0, 1.5), (2.0, 8.0)),
                  bounds=((0.9, 1.6), (0.0, 50.0)), steps=(0.05, 2.0), base=Params(), v_ref=-50.0, **kw):
    """Original 'Hebbian-style' rule: error-driven update (supervised, delta-rule-like). See report."""
    rng = np.random.default_rng(seed)
    g_exc = rng.uniform(*init[0]); g_sh = rng.uniform(*init[1])
    tg = targets or {(0, 0): 0, (1, 0): 1, (0, 1): 1, (1, 1): 0}
    loss, ge_h, gs_h = [], [], []
    for _ in range(n_epochs):
        L = 0.0
        for (x1, x2), yt in tg.items():
            p = base.with_(g_exc=g_exc, g_shunt_max=g_sh, g_c=g_c)
            err = soft_output(x1, x2, p, v_ref=v_ref, **kw) - yt
            L += err ** 2
            if (x1 or x2) and not (x1 and x2):
                g_exc = float(np.clip(g_exc - eta * err * steps[0], *bounds[0]))
            if x1 and x2:
                g_sh = float(np.clip(g_sh + eta * err * steps[1], *bounds[1]))
        loss.append(L / 4.0); ge_h.append(g_exc); gs_h.append(g_sh)
    return g_exc, g_sh, np.array(loss), np.array(ge_h), np.array(gs_h)

def btsp_kernel(dt, tau_rise=0.5, tau_decay=3.0):
    return math.exp(dt / tau_rise) if dt <= 0 else math.exp(-dt / tau_decay)

def solve_ge_target(g_shunt_fixed, lo=0.3, hi=2.5, n_iter=30, g_c=3.7, margin=1.15, base=Params(), **kw):
    for _ in range(n_iter):
        mid = (lo + hi) / 2.0
        if simulate(1, 0, base.with_(g_exc=mid, g_shunt_max=g_shunt_fixed, g_c=g_c), **kw)['n_spikes'] > 0: hi = mid
        else: lo = mid
    return (lo + hi) / 2.0 * margin

def solve_gs_target(g_exc_fixed, lo=1.0, hi=22.0, n_iter=30, g_c=3.7, margin=1.6, base=Params(), **kw):
    for _ in range(n_iter):
        mid = (lo + hi) / 2.0
        if simulate(1, 1, base.with_(g_exc=g_exc_fixed, g_shunt_max=mid, g_c=g_c), **kw)['n_spikes'] > 0: lo = mid
        else: hi = mid
    return (lo + hi) / 2.0 * margin

def get_btsp_targets(g_c=3.7, g_shunt_probe=12.0, ge_margin=1.15, gs_margin=1.6, ge_range=(0.3, 2.5),
                     gs_range=(1.0, 22.0), base=Params(), **kw):
    ge_t = solve_ge_target(g_shunt_probe, lo=ge_range[0], hi=ge_range[1], g_c=g_c, margin=ge_margin, base=base, **kw)
    gs_t = solve_gs_target(ge_t, lo=gs_range[0], hi=gs_range[1], g_c=g_c, margin=gs_margin, base=base, **kw)
    return ge_t, gs_t

def one_shot_btsp(ge0, gs0, ge_t, gs_t, jitter_sigma=0.0, seed=None):
    rng = np.random.default_rng(seed)
    d1 = rng.normal(0, jitter_sigma) if jitter_sigma > 0 else 0.0
    d2 = rng.normal(0, jitter_sigma) if jitter_sigma > 0 else 0.0
    k = float(np.clip((btsp_kernel(d1) + btsp_kernel(d2)) / 2.0, 0.0, 1.0))
    return ge0 + k * (ge_t - ge0), gs0 + k * (gs_t - gs0), k

# ---------------------------- statistics ------------------------------------
def clopper_pearson(k, n, alpha=0.05):
    from scipy.stats import beta
    lo = 0.0 if k == 0 else beta.ppf(alpha / 2, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(1 - alpha / 2, k + 1, n - k)
    return float(lo), float(hi)

def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h

def env_info():
    import sys, platform, scipy, pandas, matplotlib
    return {'python': sys.version.split()[0], 'numpy': np.__version__, 'scipy': scipy.__version__,
            'pandas': pandas.__version__, 'matplotlib': matplotlib.__version__, 'platform': platform.platform()}
