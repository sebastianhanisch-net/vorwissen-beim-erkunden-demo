"""Suchen oder bleiben? - interaktive Konzept-Demo zum Posterior-Sampling
Sebastian Hanisch - Operations Research und Machine Learning

Teil der Reihe „Erkunden bei seltener Belohnung“. Ein Lerner zieht sich aus dem, was er für möglich hält, ein Modell der Welt und handelt danach.
Was muss er vorher für möglich halten, damit daraus gezieltes Suchen wird?

Lauffähig mit: streamlit run app.py
"""

# ruff: noqa: E402  (die Hilfsimporte stehen absichtlich hinter dem ersten Aufruf von modul_frisch)
import os

# BLAS auf einen Thread: muss vor dem ersten numpy-Import stehen (np.linalg.solve ist bei überbuchten Kernen sehr langsam).
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"

import streamlit as st

import modul_frisch

modul_frisch.aktualisieren(__file__)      # vor den Hilfsimporten: nach einem Update neu laden, bevor einzelne Namen importiert werden

import vbe_constants as C
import vbe_evaluation as E
import vbe_texte as T
import vbe_visualization as V
from vbe_lauf import lauf_mit_besuchen
from vbe_layout import dunkles_design, kopf_css
from vbe_presets import (
    init_session_state_defaults,
    load_permalink_settings,
    randomize_seed,
    sidebar_presets,
    sync_query_params,
)

modul_frisch.aktualisieren(__file__)      # zweiter Aufruf: Stand der eben erst geladenen Hilfsmodule merken

st.set_page_config(page_title="Suchen oder bleiben? – Sebastian Hanisch", layout="wide")


@st.cache_data(show_spinner=False)
def _daten():
    return E.lies_zellen(), E.lies_wahl()


@st.cache_data(show_spinner="Ein Lauf wird gerechnet …", max_entries=40)
def _lauf(kappa, mu, seed):
    return lauf_mit_besuchen(kappa, mu, seed, C.LAUF_BUDGET)


ZELL, WAHL = _daten()

# Fester Kopf: nur der Titel bleibt beim Scrollen oben (Stylesheet in vbe_layout.py).
st.html(kopf_css(dunkles_design()))
with st.container(key="kopf"):
    st.title("🧭 Suchen oder bleiben?")
st.markdown(T.INTRO)

with st.expander("So funktioniert die Demo", expanded=True):
    st.markdown(T.ABLAUF)

st.caption("🔗 Die Adresszeile oben spiegelt Ihre aktuelle Konfiguration wider – einfach kopieren, um ein Beispiel zu teilen.")

load_permalink_settings()
init_session_state_defaults()

with st.sidebar:
    sidebar_presets()  # Schnellstart oben, das aktive Beispiel ist hervorgehoben
    st.header("⚙️ Einstellungen")
    seed = st.number_input("Zufalls-Seed (Reiter 3)", C.SEEDS_MESSEN[0], C.SEEDS_MESSEN[-1], key="seed", step=1,
                           help="Welche Türlage und welche Zufallszüge der Lauf in Reiter 3 bekommt. 3000 bis 3029 sind die Seeds der Mediane.")
    st.button("🎲 Anderer Zufalls-Seed", width="stretch", on_click=randomize_seed)

st.subheader("Was muss er vorher für möglich halten?")
st.caption("Reiter 1 und 2 zeigen vorgerechnete Mediane über 30 Läufe. Reiter 3 rechnet einen Lauf live.")

tab1, tab2, tab3 = st.tabs(["1 · Suchen oder bleiben?", "2 · Das ganze Vorwissen", "3 · Ein Lauf"])

# --- Reiter 1 ---------------------------------------------------------------------------------------------------------------------------------
with tab1:
    welt1 = st.radio("Welt", list(C.TAB1_WELTEN), format_func=C.WELT_NAMEN.get, key="welt1", horizontal=True)
    mu1 = st.select_slider("μ: Wie oft erwartet er eine Belohnung?", options=list(C.MU), format_func=E.mu_text, key="mu1",
                           help="Die erwartete Belohnung einer noch nie probierten Aktion. κ ist hier fest 0,001.")
    st.markdown(C.WELT_KURZ[welt1])
    zeile = {m: E.raster_zelle(ZELL, welt1, C.KAPPA_REITER1, m) for m in C.MU}
    rmax1 = E.vergleich(ZELL, welt1, "rmax")["median"]
    opt1 = E.vergleich(ZELL, welt1, "opt")["median"]
    z = zeile[mu1]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Erste Belohnung nach", E.schritte(z["median_treffer"]), help="Schritte bis zum ersten Fund (Median über 30 Läufe).")
    m2.metric("Danach bis gelöst", E.schritte(z["median_danach"]), help="Schritte vom ersten Fund bis gelöst (Median der Differenzen).")
    m3.metric("Gelöst nach", E.schritte(z["median"]), help="Median der Schritte bis gelöst. Er ist nicht die Summe der beiden linken Mediane.")
    m4.metric("Läufe ohne Lösung", f"{z['nie']} von {z['n']}", help=f"Budget: {E.tausend(C.AUFGABEN[welt1][1])} Schritte je Lauf.")
    st.plotly_chart(V.suchen_bild(zeile, rmax1, opt1, mu1), width="stretch", key="bild_suchen", config={"displayModeBar": False})
    art, text = E.verdict_suchen(z, rmax1, mu1)
    getattr(st, art)(text)
    art, text = E.verdict_zeile(zeile, welt1)
    getattr(st, art)(text)
    st.caption("Die beiden Balken sind zwei getrennte Mediane, sie ergeben zusammen nicht die Raute. Die Linien sind abgestimmte Vergleichsverfahren: "
               "R-Max und Q-Learning mit hohem Startwert.")

# --- Reiter 2 ---------------------------------------------------------------------------------------------------------------------------------
with tab2:
    welt2 = st.radio("Welt", list(C.WELTEN), format_func=C.WELT_NAMEN.get, key="welt2", horizontal=True)
    st.markdown(C.WELT_KURZ[welt2])
    matrix = {(k, m): E.raster_zelle(ZELL, welt2, k, m) for k in C.KAPPA for m in C.MU}
    rmax2 = E.vergleich(ZELL, welt2, "rmax")["median"]
    gewaehlt = WAHL[welt2]["psrl"]["cfg"]
    abgestimmt = (gewaehlt["at"], gewaehlt["ra"])
    st.plotly_chart(V.karte_bild(matrix, C.AUFGABEN[welt2][1], abgestimmt), width="stretch", key="bild_karte", config={"displayModeBar": False})
    art, text = E.verdict_karte(E.zaehle_karte(matrix, rmax2), rmax2)
    getattr(st, art)(text)
    st.caption(T.karte_hinweis(ZELL, welt2, gewaehlt))

# --- Reiter 3 ---------------------------------------------------------------------------------------------------------------------------------
with tab3:
    c1, c2 = st.columns(2)
    kappa3 = c1.select_slider("κ: Rechnet er mit nie Gesehenem?", options=list(C.KAPPA_LIVE), format_func=E.kappa_text, key="kappa3",
                              help="Klein: bei probierten Aktionen (fast) nur Gesehenes, bei neuen irgendein einzelnes Feld. Groß: jeder Nachfolger "
                                   "ist ähnlich gut möglich. 1/S: ein Teil je Zustand.")
    mu3 = c2.select_slider("μ: Wie oft erwartet er eine Belohnung?", options=list(C.MU), format_func=E.mu_text, key="mu3",
                           help="Die erwartete Belohnung einer noch nie probierten Aktion.")
    st.markdown(f"Ein Lauf im Lager (2 Räume, ohne Rutschen), höchstens {E.tausend(C.LAUF_BUDGET)} Schritte. {C.WELT_KURZ[C.LAUF_WELT]}")
    lauf = _lauf(kappa3, float(mu3), int(seed))
    erg = lauf["erg"]
    m1, m2, m3 = st.columns(3)
    m1.metric("Erste Belohnung nach", "nie" if erg["treffer"] is None else E.tausend(erg["treffer"]), help="Schritte bis zum ersten Fund.")
    m2.metric("Gelöst nach", "nie" if erg["geloest_nach"] is None else E.tausend(erg["geloest_nach"]), help="Schritte, bis die gespielte Strategie gelöst hat.")
    m3.metric("Gezogene Modelle", E.tausend(erg["ziehungen"]), help="Wie oft er sich ein neues Modell der Welt gezogen hat.")
    st.plotly_chart(V.lager_bild(lauf), width="stretch", key="bild_lauf", config={"displayModeBar": False})
    art, text = E.verdict_lauf(erg["treffer"], erg["geloest_nach"], C.LAUF_BUDGET, int(seed))
    getattr(st, art)(text)
    st.caption("Je dunkler das Feld, desto öfter war er dort. Beide Bilder haben dieselbe Farbskala. „Gelöst“ kann schon beim ersten Fund eintreten, "
               "dann ist das rechte Bild leer. Grau: Wand.")

sync_query_params({"welt1": welt1, "mu1": mu1, "welt2": welt2, "kappa3": kappa3, "mu3": mu3, "seed": int(seed)})

with st.expander("🔬 Fachteil: Verfahren, Vergleich und Stellschrauben"):
    st.markdown(T.fachteil(ZELL, WAHL))

with st.expander("🚧 Wo die Annahmen enden"):
    st.markdown(T.grenzen(ZELL, WAHL))

with st.expander("📐 Mathematische Formulierung"):
    st.markdown(T.MATHE)

st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zur Reihe: [Erkunden bei seltener Belohnung](https://sebastianhanisch.net/konzepte-erkunden.html)."
)
