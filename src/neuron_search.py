"""neuron_search.py -- per-neuron conductance search (worker functions live in their own module so that
multiprocessing on Windows ('spawn') can import them without re-running any analysis script).

Question answered: for each Allen neuron (its own E_L, tau, V_th), does ANY (g_exc, g_c, g_shunt_max) on a fixed,
pre-declared grid give the XOR truth table when v_shunt_th is re-derived from Eq.(5)-(7) for that neuron?
This separates "the mechanism cannot work for this neuron" from "the single hand-chosen conductance set did not fit it".

Module in src/; imported by the scripts, not run directly.
Produces: nothing directly (supports the analyses in scripts/).
"""
import math
import dendritic_xor_model as m

# pre-declared search grid (dimensionless conductances in units of the leak conductance), ordered cheapest-first
G_EXC = [3.0, 5.0, 8.0, 12.0, 15.0, 20.0, 30.0, 40.0, 60.0]
G_C = [3.0, 6.0, 12.0, 20.0, 40.0, 80.0]
G_SH = [30.0, 60.0, 120.0]


def ss_single(E_L, g_exc, g_c):
    """Steady-state somatic voltage with ONE input on and the shunt ignored (E_syn = 0). Used only as a pre-filter:
    if even this is clearly below V_th the neuron cannot fire for that conductance pair."""
    vd = E_L / (1.0 + g_exc)
    return (E_L + g_c * (vd + E_L)) / (1.0 + 2.0 * g_c)


def search_one(args):
    """args = (index, E_L, tau, V_th, T_short). Returns a plain dict (picklable)."""
    idx, E, tau, V, T_short = args
    out = dict(index=idx, E_L=E, tau=tau, V_th=V, ceiling_blocked=int(V > E / 2.0), found=0,
               g_exc=math.nan, g_c=math.nan, g_shunt_max=math.nan, v_shunt_th=math.nan,
               n_tried=0, verified_long_T=0, margin_fire_mV=math.nan, margin_silent_mV=math.nan, error='')
    try:
        tried = 0
        best = None
        for ge in G_EXC:
            th = m.derived_v_shunt_th(ge, E)
            for gc in G_C:
                if ss_single(E, ge, gc) < V - 1.0:     # lenient pre-filter (1 mV slack)
                    continue
                for gs in G_SH:
                    p = m.allen_params(E, tau, V, g_exc=ge, g_c=gc, g_shunt_max=gs, v_shunt_th=th, T=T_short)
                    tried += 1
                    if m.classify(p)[0] == 'XOR':
                        best = (ge, gc, gs, th)
                        break
                if best:
                    break
            if best:
                break
        out['n_tried'] = tried
        if best:
            ge, gc, gs, th = best
            out.update(found=1, g_exc=ge, g_c=gc, g_shunt_max=gs, v_shunt_th=th)
            # re-verify with a long window (8 membrane time constants, at least 200 ms) and measure voltage margins
            T_long = max(200.0, 8.0 * tau)
            pl = m.allen_params(E, tau, V, g_exc=ge, g_c=gc, g_shunt_max=gs, v_shunt_th=th, T=T_long)
            out['verified_long_T'] = int(m.classify(pl)[0] == 'XOR')
            pk1 = m.simulate(1, 0, pl, spiking=False)['peak']
            pk2 = m.simulate(1, 1, pl, spiking=False)['peak']
            out['margin_fire_mV'] = pk1 - V      # >0: single-input passive peak exceeds threshold
            out['margin_silent_mV'] = V - pk2    # >0: double-input peak stays below threshold
    except Exception as e:  # never let one neuron kill the whole run
        out['error'] = repr(e)
    return out
