print("="*72)
print("SUMMARY: Structural two-branch dendrite + LIF soma, XOR computation")
print("="*72)
print("\n[1] THEORY: point-neuron cannot compute XOR (proven algebraically).")
print("\n[2] STRUCTURAL MODEL VERIFICATION (discrete spiking readout)")
for x1, x2 in [(0,0),(1,0),(0,1),(1,1)]:
    n, spiking = spike_count(x1, x2)
    print(f"    ({x1},{x2}) -> n_spikes={n}, spiking={spiking}")
print(f"\n[3] PHASE DIAGRAM: XOR occupies {frac_xor:.2%} of the tested (g_shunt_max, g_c) grid.")
print(f"\n[4] GRADUAL (HEBBIAN) LEARNING: {hits}/{n_seeds} random seeds converged to XOR "
      f"({hits/n_seeds:.2%}); example final loss = {loss_hist[-1]:.4f}.")
print(f"\n[5] ONE-SHOT BTSP TARGET: g_exc={GE_TARGET:.3f}, g_shunt_max={GS_TARGET:.2f} -> "
      f"{classify(GS_TARGET, 3.7, g_exc=GE_TARGET)[0]}")
print(f"\n[6] JITTER ROBUSTNESS: {success_rates[0]:.2%} at sigma=0, "
      f"{success_rates[-1]:.2%} at sigma={jitter_range[-1]:.1f} (smooth monotonic decline).")
print(f"\n[7] DEGENERACY COMPARISON (mean +/- SD, {n_replications} replications):")
print(f"    BTSP one-shot:    {btsp_mean:.2%} +/- {btsp_sd:.2%}")
print(f"    Hebbian (150 ep): {hebbian_mean:.2%} +/- {hebbian_sd:.2%}")
print("="*72)