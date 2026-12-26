def simulate_structural_passive(x1, x2, g_exc=1.3, g_shunt_max=40.0, g_c=3.7, T=50.0,
                                 E_L=-65.0, E_syn=0.0, E_shunt=-65.0,
                                 tau_d=10.0, tau_s=10.0,
                                 v_shunt_th=-10.0, v_shunt_slope=4.0, dt=0.1):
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
    y = np.array([E_L, E_L, E_L]); peak = y[2]
    for _ in range(int(round(T / dt))):
        y = rk4_step(y, dt)
        if y[2] > peak: peak = y[2]
    return peak

def soft_output(x1, x2, g_exc, g_shunt_max, g_c, beta=0.5):
    peak = simulate_structural_passive(x1, x2, g_exc=g_exc, g_shunt_max=g_shunt_max, g_c=g_c)
    return 1.0 / (1.0 + np.exp(-beta * (peak - (-50.0))))

TARGETS = {(0,0):0, (1,0):1, (0,1):1, (1,1):0}

def train_gradual(n_epochs=150, eta=0.6, seed=0, g_c=3.7):
    rng = np.random.default_rng(seed)
    g_exc = rng.uniform(1.0, 1.5)
    g_shunt_max = rng.uniform(2.0, 8.0)
    loss_hist, gexc_hist, gshunt_hist = [], [], []
    for epoch in range(n_epochs):
        epoch_loss = 0.0
        for (x1, x2), y_target in TARGETS.items():
            out = soft_output(x1, x2, g_exc, g_shunt_max, g_c)
            err = out - y_target
            epoch_loss += err ** 2
            if (x1 or x2) and not (x1 and x2):
                g_exc = np.clip(g_exc - eta * err * 0.05, 0.9, 1.6)
            if x1 and x2:
                g_shunt_max = np.clip(g_shunt_max + eta * err * 2.0, 0.0, 50.0)
        loss_hist.append(epoch_loss / 4.0); gexc_hist.append(g_exc); gshunt_hist.append(g_shunt_max)
    return g_exc, g_shunt_max, np.array(loss_hist), np.array(gexc_hist), np.array(gshunt_hist)

g_exc_learned, g_shunt_learned, loss_hist, gexc_hist, gshunt_hist = train_gradual(seed=0)
fig, axes = plt.subplots(1, 2, figsize=(11,3.5))
axes[0].plot(loss_hist); axes[0].set_xlabel('epoch'); axes[0].set_ylabel('MSE loss'); axes[0].set_title('Convergence')
axes[1].plot(gexc_hist, label='g_exc'); axes[1].plot(gshunt_hist, label='g_shunt_max')
axes[1].set_xlabel('epoch'); axes[1].legend(); axes[1].set_title('Learned conductances')
plt.tight_layout(); plt.savefig('structural_learning.png', dpi=130); plt.show()

name, outputs = classify(g_shunt_learned, 3.7, g_exc=g_exc_learned)
print(f"Learned: g_exc={g_exc_learned:.3f}, g_shunt_max={g_shunt_learned:.2f}, final loss={loss_hist[-1]:.4f}")
print(f"Classified as: {name}, truth-table outputs: {outputs}")

hits = 0
n_seeds = 10
for seed in range(n_seeds):
    ge, gs, lh, _, _ = train_gradual(n_epochs=150, seed=seed)
    n, _ = classify(gs, 3.7, g_exc=ge)
    hits += (n == 'XOR')
print(f"Hebbian success rate across {n_seeds} random seeds: {hits/n_seeds:.2%}")