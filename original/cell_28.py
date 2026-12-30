# Verify the re-derived, re-tuned parameters reproduce XOR under REAL Allen tau/V_th/E_L.
print(f"{'x1':>3} {'x2':>3} {'n_spikes':>9} {'is_spiking':>11} {'target':>7}")
targets = {(0,0):0, (1,0):1, (0,1):1, (1,1):0}
retuned_outputs = []
for (x1, x2), y in targets.items():
    n, spiking = spike_count(
        x1, x2, g_exc=g_exc_test, g_shunt_max=g_shunt_test, g_c=g_c_test,
        v_shunt_th=v_shunt_th_test, v_shunt_slope=4.0, T=200.0,
        E_L=E_L_real, E_shunt=E_L_real, tau_d=tau_real, tau_s=tau_real, V_th=Vth_real,
    )
    retuned_outputs.append(int(spiking))
    print(f"{x1:>3} {x2:>3} {n:>9} {str(spiking):>11} {str(bool(y)):>7}")

xor_holds_retuned = (retuned_outputs == [0,1,1,0])
print(f"\nXOR reproduced under real Allen tau/V_th/E_L, with re-tuned conductances "
      f"AND re-derived v_shunt_th: {xor_holds_retuned}")
print(f"(g_exc={g_exc_test}, g_c={g_c_test}, g_shunt_max={g_shunt_test}, v_shunt_th={v_shunt_th_test:.1f})")