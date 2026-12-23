"""Voreinstellungen: Vollständigkeit, gültige Werte, Standard gleich Voreinstellung; Permalink rastet ein."""

import pytest

import vbe_constants as C
import vbe_presets as P


def test_jede_voreinstellung_hat_einen_hilfetext_und_nur_bekannte_regler():
    assert set(C.PRESETS) == set(C.PRESET_HELP)
    for name, preset in C.PRESETS.items():
        assert set(preset) <= set(P.SETTING_SPECS), name
        assert C.PRESET_HELP[name]


def test_werte_sind_erlaubt():
    for preset in C.PRESETS.values():
        for key, wert in preset.items():
            spec = P.SETTING_SPECS[key]
            assert spec.caster(wert) == wert


def test_die_erste_voreinstellung_ist_der_standard():
    erste = next(iter(C.PRESETS))
    assert all(P.preset_wert(C.PRESETS[erste], k) == spec.default for k, spec in P.SETTING_SPECS.items())


def test_standardwerte_sind_in_den_auswahlen():
    assert C.DEFAULT_MU1 in C.MU and C.DEFAULT_MU3 in C.MU and C.DEFAULT_KAPPA3 in C.KAPPA_LIVE
    assert C.DEFAULT_WELT1 in C.TAB1_WELTEN and C.DEFAULT_WELT2 in C.WELTEN and C.DEFAULT_SEED in C.SEEDS_MESSEN
    assert C.SEEDS_MESSEN == tuple(range(3000, 3030)) and C.SEEDS_ABSTIMMEN == tuple(range(1100, 1130))


@pytest.mark.parametrize("key,roh,soll", [
    ("mu1", "0.004", 3e-3), ("mu1", "0.007", 0.01), ("mu1", "5", 0.99), ("kappa3", "1/S", "1/S"), ("kappa3", "0.5", 1.0),
    ("kappa3", "1e-9", 1e-4), ("seed", "1", 3000), ("seed", "99999", 3029), ("welt2", "lager2p", "lager2p"),
])
def test_permalink_rastet_ein(key, roh, soll):
    assert P.SETTING_SPECS[key].caster(roh) == soll


@pytest.mark.parametrize("key,roh", [("mu1", "nan"), ("mu1", "-1"), ("mu1", "x"), ("kappa3", "x"), ("seed", "x"), ("welt1", "lager9")])
def test_permalink_lehnt_unsinn_ab(key, roh):
    with pytest.raises((ValueError, TypeError)):
        P.SETTING_SPECS[key].caster(roh)
