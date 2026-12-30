def btsp_kernel(dt, tau_rise=0.5, tau_decay=3.0):
    if dt <= 0:
        return np.exp(dt / tau_rise)
    else:
        return np.exp(-dt / tau_decay)

def solve_ge_target(g_shunt_fixed, lo=0.3, hi=2.5, n_iter=30, g_c=3.7):
    for _ in range(n_iter):
        mid = (lo + hi) / 2.0
        _, _, _, vs, _, is_spiking = simulate_structural(1, 0, g_exc=mid, g_shunt_max=g_shunt_fixed, g_c=g_c)
        if is_spiking: hi = mid
        else: lo = mid
    return (lo + hi) / 2.0 * 1.15

def solve_gs_target(g_exc_fixed, lo=1.0, hi=22.0, n_iter=30, g_c=3.7, margin=1.6):
    for _ in range(n_iter):
        mid = (lo + hi) / 2.0
        _, _, _, vs, _, is_spiking = simulate_structural(1, 1, g_exc=g_exc_fixed, g_shunt_max=mid, g_c=g_c)
        if is_spiking: lo = mid
        else: hi = mid
    boundary = (lo + hi) / 2.0
    return boundary * margin

def get_btsp_targets(g_c=3.7, g_shunt_probe=12.0):
    ge_t = solve_ge_target(g_shunt_probe, g_c=g_c)
    gs_t = solve_gs_target(ge_t, g_c=g_c)
    return ge_t, gs_t

def one_shot_btsp(g_exc_init, g_shunt_init, ge_target, gs_target, jitter_sigma=0.0, seed=None):
    rng = np.random.default_rng(seed)
    dt1 = rng.normal(0, jitter_sigma) if jitter_sigma > 0 else 0.0
    dt2 = rng.normal(0, jitter_sigma) if jitter_sigma > 0 else 0.0
    k = np.clip((btsp_kernel(dt1) + btsp_kernel(dt2)) / 2.0, 0.0, 1.0)
    g_exc_new = g_exc_init + k * (ge_target - g_exc_init)
    g_shunt_new = g_shunt_init + k * (gs_target - g_shunt_init)
    return g_exc_new, g_shunt_new

GE_TARGET, GS_TARGET = get_btsp_targets()
name, outputs = classify(GS_TARGET, 3.7, g_exc=GE_TARGET)
print(f"BTSP target: g_exc={GE_TARGET:.3f}, g_shunt_max={GS_TARGET:.2f} -> {name}, {outputs}")

g_exc_init, g_shunt_init = 1.2, 3.0
g_exc_b, g_shunt_b = one_shot_btsp(g_exc_init, g_shunt_init, GE_TARGET, GS_TARGET, jitter_sigma=0.0, seed=0)
print(f"Start: g_exc={g_exc_init}, g_shunt_max={g_shunt_init}")
print(f"After one well-timed BTSP plateau: g_exc={g_exc_b:.3f}, g_shunt_max={g_shunt_b:.2f}")
print(f"Result: {classify(g_shunt_b, 3.7, g_exc=g_exc_b)}")