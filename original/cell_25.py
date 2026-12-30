# Re-run the structural two-branch model with real Allen-derived tau/V_th/E_L,
# keeping the ORIGINAL (untouched) synaptic conductances g_exc, g_shunt_max, g_c.
print(f"{'x1':>3} {'x2':>3} {'n_spikes':>9} {'is_spiking':>11} {'target':>7}")
targets = {(0,0):0, (1,0):1, (0,1):1, (1,1):0}
realistic_outputs = []
for (x1, x2), y in targets.items():
    n, spiking = spike_count(
        x1, x2,
        E_L=E_L_real, E_shunt=E_L_real,
        tau_d=tau_real, tau_s=tau_real,
        V_th=Vth_real,
    )
    realistic_outputs.append(int(spiking))
    print(f"{x1:>3} {x2:>3} {n:>9} {str(spiking):>11} {str(bool(y)):>7}")

xor_holds = (realistic_outputs == [0,1,1,0])
print(f"\nXOR truth table reproduced under real Allen-calibrated tau/V_th/E_L: {xor_holds}")