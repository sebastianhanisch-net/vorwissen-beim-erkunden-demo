"""Layout: fester Kopf, Schnellstart oben in der Seitenleiste, aktives Beispiel hervorgehoben, höchstens zwei Regler je Reiter.

Die Hervorhebung ist zustandslos (`aktives_preset` vergleicht jeden Regler aus SETTING_SPECS); der Test stellt sicher, dass wirklich JEDER Regler
(Seitenleiste und Reiter) dort steht."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import vbe_constants as C
import vbe_presets as P

APP = str(Path(__file__).resolve().parent.parent / "app.py")
REGLER_ARTEN = ("slider", "number_input", "select_slider", "selectbox", "radio", "toggle", "checkbox", "text_input")


def _app() -> AppTest:
    at = AppTest.from_file(APP, default_timeout=180)
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    return at


def _typen(at) -> dict:
    return {b.label: b.proto.type for b in at.sidebar.button if b.label in C.PRESETS}


def _regler(at, key):
    for art in REGLER_ARTEN:
        try:
            return getattr(at, art)(key=key)
        except KeyError:
            continue
    raise AssertionError(f"Regler {key} steht nicht in der App")


def _anderer_wert(at, key):
    """Ein anderer Wert als der jetzige. Für die Regler des Live-Laufs Werte mit kurzer Rechenzeit (die Ränder prüft test_app)."""
    regler = _regler(at, key)
    kurz = {"kappa3": ("1/S", 0.01), "mu3": (3e-3, 0.01)}
    if key in kurz:
        return next(w for w in kurz[key] if w != regler.value)
    spec = P.SETTING_SPECS[key]
    return spec.hi if regler.value != spec.hi else spec.lo


def test_voreinstellungen_stehen_in_der_seitenleiste():
    at = _app()
    assert [b.label for b in at.sidebar.button][: len(C.PRESETS)] == list(C.PRESETS)
    assert not [b for b in at.main.button if b.label in C.PRESETS]


def test_titel_steht_im_festen_kopf():
    at = _app()
    assert "st-key-kopf" in " ".join(h.proto.body for h in at.get("html"))
    assert at.title[0].value == "🧭 Suchen oder bleiben?"


def test_beim_start_ist_genau_das_erste_beispiel_hervorgehoben():
    typen = _typen(_app())
    assert [n for n, t in typen.items() if t == "primary"] == [next(iter(C.PRESETS))]


@pytest.mark.slow
@pytest.mark.parametrize("name", list(C.PRESETS))
def test_angeklicktes_beispiel_setzt_jeden_regler_und_ist_hervorgehoben(name):
    at = _app()
    for key in P.SETTING_SPECS:
        _regler(at, key).set_value(_anderer_wert(at, key))
    at.run()
    at.sidebar.button(key=f"preset_{name}").click().run()
    assert not at.exception
    for key in P.SETTING_SPECS:
        assert _regler(at, key).value == P.preset_wert(C.PRESETS[name], key), (name, key)
    assert [n for n, t in _typen(at).items() if t == "primary"] == [name]
    at.run()
    assert [n for n, t in _typen(at).items() if t == "primary"] == [name]


def test_jeder_regler_steht_in_setting_specs():
    at = _app()
    schluessel = {w.key for art in REGLER_ARTEN for w in getattr(at, art) if w.key}
    assert schluessel == set(P.SETTING_SPECS)


@pytest.mark.slow
@pytest.mark.parametrize("key", list(P.SETTING_SPECS))
def test_jede_aenderung_eines_reglers_hebt_die_hervorhebung_auf(key):
    at = _app()
    _regler(at, key).set_value(_anderer_wert(at, key)).run()
    assert not at.exception
    assert "primary" not in _typen(at).values()
    name = next(iter(C.PRESETS))
    at.sidebar.button(key=f"preset_{name}").click().run()
    assert _typen(at)[name] == "primary"


def test_drei_reiter_mit_hoechstens_zwei_reglern():
    at = _app()
    assert [t.label for t in at.tabs] == ["1 · Suchen oder bleiben?", "2 · Das ganze Vorwissen", "3 · Ein Lauf"]
    for tab in at.tabs:
        assert 1 <= sum(len(getattr(tab, art)) for art in REGLER_ARTEN) <= 2
        assert len(tab.get("plotly_chart")) == 1
