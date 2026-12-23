"""Permalink (Begrenzen, Einrasten), Schnellstart und Zufalls-Seed. Jeder Regler steht in SETTING_SPECS, ein Preset setzt jeden Regler."""

import math
import random
from dataclasses import dataclass
from typing import Callable

import streamlit as st

import vbe_constants as C


@dataclass(frozen=True)
class SettingSpec:
    url_param: str
    caster: Callable
    default: object
    lo: object = None
    hi: object = None


def _aus(werte):
    """Nur einer der erlaubten Werte; alles andere ist ungültig und wird ignoriert."""
    def cast(value):
        if value in werte:
            return value
        raise ValueError(value)
    return cast


def _naechster(werte):
    """Auf den nächsten erlaubten Wert einrasten (auf der logarithmischen Skala, kleinerer Wert bei Gleichstand)."""
    def cast(value):
        x = float(value)
        if not math.isfinite(x) or x <= 0:
            raise ValueError(value)
        return min(werte, key=lambda w: (abs(math.log10(w) - math.log10(x)), w))
    return cast


def _kappa(werte):
    zahlen = [w for w in werte if w != "1/S"]
    naechster = _naechster(zahlen)

    def cast(value):
        if str(value).strip() == "1/S":
            return "1/S"
        return naechster(value)
    return cast


def _seed(value):
    x = int(value)
    return min(max(x, C.SEEDS_MESSEN[0]), C.SEEDS_MESSEN[-1])


SETTING_SPECS = {
    "welt1": SettingSpec("welt", _aus(C.TAB1_WELTEN), C.DEFAULT_WELT1, C.TAB1_WELTEN[0], C.TAB1_WELTEN[-1]),
    "mu1": SettingSpec("mu", _naechster(C.MU), C.DEFAULT_MU1, C.MU[0], C.MU[-1]),
    "welt2": SettingSpec("karte", _aus(C.WELTEN), C.DEFAULT_WELT2, C.WELTEN[0], C.WELTEN[-1]),
    "kappa3": SettingSpec("kappa", _kappa(C.KAPPA_LIVE), C.DEFAULT_KAPPA3, C.KAPPA_LIVE[0], C.KAPPA_LIVE[-1]),
    "mu3": SettingSpec("laufmu", _naechster(C.MU), C.DEFAULT_MU3, C.MU[0], C.MU[-1]),
    "seed": SettingSpec("seed", _seed, C.DEFAULT_SEED, C.SEEDS_MESSEN[0], C.SEEDS_MESSEN[-1]),
}
PRESET_KEYS = {k: k for k in SETTING_SPECS}


def init_session_state_defaults():
    for state_key, spec in SETTING_SPECS.items():
        if state_key not in st.session_state:
            st.session_state[state_key] = spec.default


def load_permalink_settings():
    """Einmal je Sitzung: Werte aus der Adresszeile übernehmen, eingerastet; Unlesbares wird ignoriert."""
    if "permalink_loaded" in st.session_state:
        return
    qp = st.query_params
    for state_key, spec in SETTING_SPECS.items():
        if spec.url_param in qp:
            try:
                st.session_state[state_key] = spec.caster(qp[spec.url_param])
            except (ValueError, TypeError, OverflowError):
                continue
    st.session_state["permalink_loaded"] = True


def sync_query_params(values):
    """`values`: {state_key: aktueller Wert}; die Adresszeile spiegelt die Konfiguration."""
    try:
        for state_key, value in values.items():
            st.query_params[SETTING_SPECS[state_key].url_param] = str(value)
    except Exception:
        pass


def preset_wert(preset, state_key):
    """Wert, den ein Preset für diesen Regler meint (ohne Eintrag: der Standardwert)."""
    return preset.get(state_key, SETTING_SPECS[state_key].default)


def apply_preset(name):
    """Setzt JEDEN Regler: ein Preset ohne Eintrag für einen Regler meint dessen Standardwert."""
    for state_key in SETTING_SPECS:
        st.session_state[state_key] = preset_wert(C.PRESETS[name], state_key)


def aktives_preset():
    """Name des Presets, dessen Werte genau den aktuellen Einstellungen entsprechen, sonst None."""
    for name, preset in C.PRESETS.items():
        if all(st.session_state.get(sk, spec.default) == preset_wert(preset, sk) for sk, spec in SETTING_SPECS.items()):
            return name
    return None


def sidebar_presets():
    """Schnellstart oben in der Seitenleiste; das aktive Preset ist hervorgehoben (`type="primary"`)."""
    st.header("🎯 Schnellstart")
    st.caption("Ein Beispiel laden:")
    aktiv = aktives_preset()
    for name in C.PRESETS:
        st.button(name, width="stretch", on_click=apply_preset, args=(name,), help=C.PRESET_HELP.get(name, ""), key=f"preset_{name}",
                  type="primary" if aktiv == name else "secondary")


def randomize_seed():
    st.session_state["seed"] = random.randint(C.SEEDS_MESSEN[0], C.SEEDS_MESSEN[-1])
