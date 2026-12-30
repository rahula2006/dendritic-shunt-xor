def simulate_structural(x1, x2, g_exc=1.3, g_shunt_max=40.0, g_c=3.7, T=50.0,
                         E_L=-65.0, E_syn=0.0, E_shunt=-65.0,
                         tau_d=10.0, tau_s=10.0,
                         v_shunt_th=-10.0, v_shunt_slope=4.0,
                         V_th=-50.0, V_reset=-65.0, tau_ref=2.0, dt=0.1):
    def deriv(y):
        Vd1, Vd2, Vs = y
        I_exc1 = g_exc * x1 * (E_syn - Vd1)
        I_exc2 = g_exc * x2 * (E_syn - Vd2)
        dVd1 = (-(Vd1 - E_L) + I_exc1) / tau_d
        dVd2 = (-(Vd2 - E_L) + I_exc2) / tau_d
        v_sum = (Vd1 - E_L) + (Vd2 - E_L)
        activation = 1.0 / (1.0 + np.exp(-(v_sum - (v_shunt_th - E_L)) / v_shunt_slope))
        g_shunt = g_shunt_max * activation
        I_coupling = g_c * ((Vd1 - Vs) + (Vd2 - Vs)) - g_shunt * (Vs - E_shunt)
        dVs = (-(Vs - E_L) + I_coupling) / tau_s
        return np.array([dVd1, dVd2, dVs])

    def rk4_step(y, h):
        k1 = deriv(y); k2 = deriv(y + 0.5*h*k1)
        k3 = deriv(y + 0.5*h*k2); k4 = deriv(y + h*k3)
        return y + (h/6.0) * (k1 + 2*k2 + 2*k3 + k4)

    t_current = 0.0
    y = np.array([E_L, E_L, E_L])
    refractory_left = 0.0
    spike_times = []
    t_hist=[0.0]; vd1_hist=[y[0]]; vd2_hist=[y[1]]; vs_hist=[y[2]]
    n_steps = int(round(T / dt))
    for _ in range(n_steps):
        y = rk4_step(y, dt)
        if refractory_left > 0.0:
            y[2] = V_reset; refractory_left -= dt
        elif y[2] >= V_th:
            spike_times.append(t_current + dt)
            y[2] = V_reset; refractory_left = tau_ref - dt
        t_current += dt
        t_hist.append(t_current); vd1_hist.append(y[0]); vd2_hist.append(y[1]); vs_hist.append(y[2])
    is_spiking = len(spike_times) > 0
    return (np.array(t_hist), np.array(vd1_hist), np.array(vd2_hist),
            np.array(vs_hist), spike_times, is_spiking)

def spike_count(x1, x2, **kw):
    *_, spike_times, is_spiking = simulate_structural(x1, x2, **kw)
    return len(spike_times), is_spiking

print(f"{'x1':>3} {'x2':>3} {'n_spikes':>9} {'is_spiking':>11}")
for x1, x2 in [(0,0),(1,0),(0,1),(1,1)]:
    n, spiking = spike_count(x1, x2)
    print(f"{x1:>3} {x2:>3} {n:>9} {str(spiking):>11}")