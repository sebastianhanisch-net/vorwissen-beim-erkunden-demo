"""Rauchtests der App: Start, jedes Beispiel, jeder Regler an seinen Rändern, jede Welt, Permalink, Zufalls-Seed-Knopf."""

import os
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import vbe_constants as C
import vbe_presets as P

APP = str(Path(__file__).resolve().parent.parent / "app.py")
TIMEOUT = int(os.environ.get("APPTEST_TIMEOUT", "300"))


def _app(query=None) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    for k, v in (query or {}).items():
        at.query_params[k] = v
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    return at


def test_start():
    at = _app()
    assert len(at.tabs) == 3 and len(at.metric) == 7


# Das Anklicken jedes Beispiels prüft test_layout.


@pytest.mark.slow
def test_der_seed_knopf_bleibt_im_bereich():
    at = _app()
    next(b for b in at.sidebar.button if "Anderer Zufalls-Seed" in b.label).click().run()
    assert not at.exception
    assert C.SEEDS_MESSEN[0] <= at.number_input(key="seed").value <= C.SEEDS_MESSEN[-1]


@pytest.mark.slow
@pytest.mark.parametrize("welt", list(C.WELTEN))
def test_jede_welt_der_karte(welt):
    at = _app()
    at.radio(key="welt2").set_value(welt).run()
    assert not at.exception


@pytest.mark.slow
@pytest.mark.parametrize("welt", list(C.TAB1_WELTEN))
@pytest.mark.parametrize("mu", [C.MU[0], C.MU[-1]])
def test_reiter_eins_an_den_raendern(welt, mu):
    at = _app()
    at.radio(key="welt1").set_value(welt)
    at.select_slider(key="mu1").set_value(mu).run()
    assert not at.exception


@pytest.mark.slow
@pytest.mark.parametrize("kappa,mu", [(C.KAPPA_LIVE[0], C.MU[0]), (C.KAPPA_LIVE[-1], C.MU[-1])])
def test_reiter_drei_an_den_raendern(kappa, mu):
    at = _app()
    at.select_slider(key="kappa3").set_value(kappa)
    at.select_slider(key="mu3").set_value(mu).run()
    assert not at.exception


def test_permalink():
    at = _app({"welt": "gang12", "mu": "0.0031", "karte": "lager2p", "kappa": "1/S", "laufmu": "0.99", "seed": "3005"})
    assert at.radio(key="welt1").value == "gang12" and at.select_slider(key="mu1").value == 3e-3
    assert at.radio(key="welt2").value == "lager2p" and at.select_slider(key="kappa3").value == "1/S"
    assert at.select_slider(key="mu3").value == 0.99 and at.number_input(key="seed").value == 3005


def test_permalink_mit_unsinn_faellt_auf_den_standard_zurueck():
    at = _app({"welt": "mond", "mu": "abc", "kappa": "-3", "seed": "x"})
    for key, spec in P.SETTING_SPECS.items():
        wert = at.number_input(key=key).value if key == "seed" else None
        assert wert is None or wert == spec.default
    assert at.radio(key="welt1").value == C.DEFAULT_WELT1
