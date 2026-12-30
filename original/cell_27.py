# Re-derive the coincidence threshold analytically instead of searching blindly.
# Steady-state single-branch depolarization: Vd_ss = E_L / (1 + g_exc)   (E_syn = 0)
# v_sum (single input active)  = Vd_ss - E_L
# v_sum (both inputs active)   = 2 * (Vd_ss - E_L)
# A working v_shunt_th must sit strictly between these two, converted back to absolute mV.

g_exc_test, g_c_test, g_shunt_test = 15.0, 12.0, 60.0

Vd_ss = E_L_real / (1 + g_exc_test)
v_sum_single = Vd_ss - E_L_real
v_sum_double = 2 * v_sum_single
v_shunt_th_test = (v_sum_single + v_sum_double) / 2 + E_L_real

print(f"Steady-state single-branch depolarization: Vd_ss = {Vd_ss:.2f} mV")
print(f"v_sum (single input)  = {v_sum_single:.2f}")
print(f"v_sum (double input)  = {v_sum_double:.2f}")
print(f"Re-derived v_shunt_th = {v_shunt_th_test:.2f} mV "
      f"(original hardcoded value was -10.0 mV -- far outside this window)")