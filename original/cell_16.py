def run_degeneracy_trial(n_random=15, n_epochs_hebbian=150, seed_offset=0):
    btsp_hits = 0
    for t in range(n_random):
        rng = np.random.default_rng(100+seed_offset+t)
        e0, s0 = rng.uniform(0.9, 1.6), rng.uniform(0.0, 10.0)
        e1, s1 = one_shot_btsp(e0, s0, GE_TARGET, GS_TARGET, jitter_sigma=0.0, seed=100+seed_offset+t)
        name, _ = classify(s1, 3.7, g_exc=e1)
        btsp_hits += (name == 'XOR')
    hebbian_hits = 0
    for t in range(n_random):
        g_e, g_s, lh, _, _ = train_gradual(n_epochs=n_epochs_hebbian, seed=200+seed_offset+t)
        name, _ = classify(g_s, 3.7, g_exc=g_e)
        hebbian_hits += (name == 'XOR')
    return btsp_hits/n_random, hebbian_hits/n_random

n_random = 15          # <-- FIX: define at module scope so it's available after the loop
n_epochs_hebbian = 150
n_replications = 5
btsp_fracs, hebbian_fracs = [], []
for rep in range(n_replications):
    b, h = run_degeneracy_trial(n_random=n_random, n_epochs_hebbian=n_epochs_hebbian, seed_offset=rep*1000)
    btsp_fracs.append(b); hebbian_fracs.append(h)

btsp_mean, btsp_sd = np.mean(btsp_fracs), np.std(btsp_fracs)
hebbian_mean, hebbian_sd = np.mean(hebbian_fracs), np.std(hebbian_fracs)

print(f"XOR region as fraction of full parameter grid: {frac_xor:.2%}")
print(f"BTSP one-shot reach fraction:   {btsp_mean:.2%} +/- {btsp_sd:.2%} (SD across {n_replications} replications)")
print(f"Hebbian (150 ep) reach fraction: {hebbian_mean:.2%} +/- {hebbian_sd:.2%} (SD across {n_replications} replications)")

plt.figure(figsize=(5,4))
plt.bar(['BTSP\n(1 shot)', 'Hebbian\n(150 epochs)'], [btsp_mean, hebbian_mean],
        yerr=[btsp_sd, hebbian_sd], capsize=6, color=['#2ca02c',"#2780bf"])
plt.ylabel('Fraction of random inits reaching XOR')
plt.title('Degeneracy: capture volume, BTSP vs Hebbian (structural model)')
plt.ylim(0, 1.05)
plt.tight_layout(); plt.savefig('structural_degeneracy.png', dpi=130); plt.show()

# --- Formal statistical test: BTSP vs Hebbian success rates ---
from math import sqrt, erf

def two_proportion_z_test(successes_a, n_a, successes_b, n_b):
    p_a = successes_a / n_a
    p_b = successes_b / n_b
    p_pool = (successes_a + successes_b) / (n_a + n_b)
    se = sqrt(p_pool * (1 - p_pool) * (1/n_a + 1/n_b))
    if se == 0:
        return p_a, p_b, None, None
    z = (p_a - p_b) / se
    p_value = 2 * (1 - 0.5 * (1 + erf(abs(z) / sqrt(2))))
    return p_a, p_b, z, p_value

total_btsp_hits = int(round(np.mean(btsp_fracs) * n_random * n_replications))
total_hebbian_hits = int(round(np.mean(hebbian_fracs) * n_random * n_replications))
total_n = n_random * n_replications

p_a, p_b, z_stat, p_val = two_proportion_z_test(total_btsp_hits, total_n, total_hebbian_hits, total_n)
print(f"\nTwo-proportion z-test, BTSP ({total_btsp_hits}/{total_n}) vs Hebbian ({total_hebbian_hits}/{total_n}):")
if z_stat is None:
    print("  Degenerate case: both proportions are identical (e.g. both 100% or both 0%) "
          "across every trial -- no variance to test. This itself is reported as the finding: "
          "under the conditions tested, the two rules are statistically indistinguishable "
          "in reliability (a ceiling/floor effect), not that one is superior.")
else:
    print(f"  z = {z_stat:.3f}, p = {p_val:.4f}")
    if p_val < 0.05:
        print("  Statistically significant difference (alpha=0.05).")
    else:
        print("  No statistically significant difference (alpha=0.05).")