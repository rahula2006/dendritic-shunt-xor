def btsp_success_rate(jitter_sigma, n_trials=60, seed_base=0):
    successes = 0
    for t in range(n_trials):
        rng = np.random.default_rng(seed_base + t)
        e0, s0 = rng.uniform(0.9, 1.6), rng.uniform(0.0, 10.0)
        e1, s1 = one_shot_btsp(e0, s0, GE_TARGET, GS_TARGET, jitter_sigma=jitter_sigma, seed=5000+seed_base+t)
        name, _ = classify(s1, 3.7, g_exc=e1)
        successes += (name == 'XOR')
    p = successes / n_trials
    se = np.sqrt(p * (1-p) / n_trials)
    return p, se

jitter_range = np.linspace(0, 3.0, 13)
results = [btsp_success_rate(sig) for sig in jitter_range]
success_rates = [r[0] for r in results]
success_se = [r[1] for r in results]

plt.figure(figsize=(6,4))
plt.errorbar(jitter_range, success_rates, yerr=[1.96*se for se in success_se], marker='o', capsize=3)
plt.xlabel('Presynaptic timing jitter sigma (kernel-tau units)')
plt.ylabel('XOR-conversion success rate (95% CI)')
plt.title('BTSP one-shot robustness to timing jitter (structural model)')
plt.ylim(-0.05, 1.05)
plt.tight_layout(); plt.savefig('structural_jitter_robustness.png', dpi=130); plt.show()

print(f"Success at sigma=0:   {success_rates[0]:.2%} +/- {1.96*success_se[0]:.2%}")
print(f"Success at sigma={jitter_range[-1]:.1f}: {success_rates[-1]:.2%} +/- {1.96*success_se[-1]:.2%}")