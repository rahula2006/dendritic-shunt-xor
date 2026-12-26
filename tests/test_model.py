"""Unit tests for dendritic_xor_model.py.  Run from the repository root:  python -m pytest -q tests"""
import os, sys
import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))
import dendritic_xor_model as m


def test_default_xor_truth_table():
    out, counts = m.truth_table(m.Params())
    assert out == (0, 1, 1, 0) and counts == [0, 6, 6, 0]


def test_model_is_deterministic():
    assert m.truth_table(m.Params()) == m.truth_table(m.Params())


def test_shunt_necessary():
    assert m.classify(m.Params(), arch='noshunt')[0] == 'OR'


def test_steady_state_formula():
    vd, v1, v2 = m.steady_vsum(15.0, -70.21)
    assert abs(vd + 4.38812) < 1e-4 and abs(v2 - 131.64) < 0.02
    assert abs(m.derived_v_shunt_th(15.0, -70.21) - 28.52) < 0.01


def test_matches_original_code():
    """The revised simulator must reproduce the original notebook function (original/cell_04.py)."""
    f = os.path.join(ROOT, 'original', 'cell_04.py')
    if not os.path.exists(f):
        pytest.skip('original/cell_04.py not present')
    ns = {'np': np}
    exec(open(f).read().split("print(f\"{'x1'")[0], ns)
    for x1, x2 in m.PATTERNS:
        _, _, _, s, sp, _ = ns['simulate_structural'](x1, x2)
        r = m.simulate(x1, x2, m.Params(), record=True)
        assert np.allclose(sp, r['spike_times'], atol=1e-9)
        assert abs(s - r['Vs']).max() < 1e-12          # measured difference: about 7e-15 mV


def test_btsp_perfect_timing_reaches_target():
    ge, gs = m.get_btsp_targets()
    e1, s1, k = m.one_shot_btsp(1.0, 2.0, ge, gs, 0.0)
    assert abs(e1 - ge) < 1e-12 and k == 1.0
    assert m.classify(m.Params(g_exc=ge, g_shunt_max=gs))[0] == 'XOR'


def test_gradual_rule_follows_its_target():
    """The gradual rule is supervised: if the (1,1) target is 1 the shunt must not be driven up toward its bound (50)."""
    ge, gs, *_ = m.train_gradual(seed=0, n_epochs=30, targets={(0, 0): 0, (1, 0): 1, (0, 1): 1, (1, 1): 1})
    assert gs < 10
