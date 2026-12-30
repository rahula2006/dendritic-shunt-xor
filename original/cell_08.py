TRUTH_TABLES = {'XOR':[0,1,1,0], 'AND':[0,0,0,1], 'OR':[0,1,1,1]}

def classify(g_shunt_max, g_c, g_exc=1.3):
    outputs = []
    for x1, x2 in [(0,0),(1,0),(0,1),(1,1)]:
        _, is_spiking = spike_count(x1, x2, g_exc=g_exc, g_shunt_max=g_shunt_max, g_c=g_c)
        outputs.append(int(is_spiking))
    for name, table in TRUTH_TABLES.items():
        if outputs == table:
            return name, outputs
    return 'other', outputs

g_shunt_range = np.linspace(0, 50, 26)
g_c_range = np.linspace(1.0, 6.0, 16)
label_map = {'XOR':0, 'AND':1, 'OR':2, 'other':3}
grid = np.zeros((len(g_c_range), len(g_shunt_range)))
for i, gc in enumerate(g_c_range):
    for j, gs in enumerate(g_shunt_range):
        name, _ = classify(gs, gc)
        grid[i, j] = label_map[name]

fig, ax = plt.subplots(figsize=(7,5))
im = ax.imshow(grid, origin='lower', aspect='auto', cmap='tab10', vmin=0, vmax=3,
               extent=[g_shunt_range[0], g_shunt_range[-1], g_c_range[0], g_c_range[-1]])
ax.set_xlabel('g_shunt_max'); ax.set_ylabel('g_c (branch-soma coupling)')
ax.set_title('Computed Boolean function across parameter space (structural model)')
cbar = plt.colorbar(im, ticks=[0,1,2,3]); cbar.ax.set_yticklabels(['XOR','AND','OR','other'])
plt.tight_layout(); plt.savefig('structural_phase_diagram.png', dpi=130); plt.show()

frac_xor = (grid==0).mean()
# --- Bootstrap 95% CI on the XOR-fraction point estimate ---
# Resample grid cells with replacement to quantify uncertainty in the
# reported percentage, rather than reporting a bare point estimate.
n_boot = 2000
flat_xor = (grid == 0).flatten().astype(float)
rng_boot = np.random.default_rng(42)
boot_fracs = np.array([
    rng_boot.choice(flat_xor, size=len(flat_xor), replace=True).mean()
    for _ in range(n_boot)
])
ci_lo, ci_hi = np.percentile(boot_fracs, [2.5, 97.5])
print(f"Fraction of parameter grid producing exact XOR: {frac_xor:.2%} "
      f"(bootstrap 95% CI: {ci_lo:.2%} - {ci_hi:.2%}, n_boot={n_boot})")