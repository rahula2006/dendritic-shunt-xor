print("=== Shape & dtypes ===")
print(allen.shape)
print(allen[['vrest', 'tau', 'threshold_v_long_square']].dtypes)

print("\n=== Missing values ===")
print(allen[['vrest', 'tau', 'threshold_v_long_square']].isna().sum())

print("\n=== Full descriptive stats ===")
print(allen[['vrest', 'tau', 'threshold_v_long_square']].describe())

print("\n=== Sanity check: any biologically impossible values? ===")
print("vrest outside -100 to -40 mV:", ((allen['vrest'] < -100) | (allen['vrest'] > -40)).sum())
print("tau outside 0.5 to 100 ms:   ", ((allen['tau'] < 0.5) | (allen['tau'] > 100)).sum())
print("threshold outside -70 to -10:", ((allen['threshold_v_long_square'] < -70) | (allen['threshold_v_long_square'] > -10)).sum())

print("\n=== Duplicate specimen_ids? ===")
print("Duplicates:", allen['specimen_id'].duplicated().sum(), "out of", len(allen))

print("\n=== Is vrest more depolarized than threshold anywhere (nonsensical)? ===")
bad_rows = allen[allen['vrest'] > allen['threshold_v_long_square']]
print(f"{len(bad_rows)} rows where resting potential > spike threshold (should be 0 or near-0)")