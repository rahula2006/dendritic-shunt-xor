import pandas as pd
from scipy.stats import percentileofscore
from pathlib import Path

allen_path = Path(r"allen_human_ephys_features.csv")

if not allen_path.is_file():
    raise FileNotFoundError(f"Allen CSV file not found: {allen_path}")

print(f"Using Allen CSV file: {allen_path}")

allen = pd.read_csv(allen_path)
print(f"Loaded {len(allen)} real human cortical specimens from the Allen Cell Types Database.")

# This model's hand-set constants (Section 2)
model_params = {
    'vrest': -65.0,
    'tau': 10.0,
    'threshold_v_long_square': -50.0,
}

print(f"\n{'parameter':<26}{'model':>8}{'real mean':>12}{'real median':>13}{'real SD':>10}{'percentile':>12}")
allen_real = {}
for key, model_val in model_params.items():
    pct = percentileofscore(allen[key], model_val, kind='mean')
    allen_real[key] = {'mean': allen[key].mean(), 'median': allen[key].median(), 'sd': allen[key].std()}
    print(f"{key:<26}{model_val:>8.2f}{allen[key].mean():>12.2f}{allen[key].median():>13.2f}{allen[key].std():>10.2f}{pct:>11.1f}%")

E_L_real  = allen['vrest'].median()
tau_real  = allen['tau'].median()
Vth_real  = allen['threshold_v_long_square'].median()
print(f"\nUsing real medians going forward: E_L={E_L_real:.2f} mV, tau={tau_real:.2f} ms, V_th={Vth_real:.2f} mV")