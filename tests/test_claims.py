"""Jede Aussage aus README, App und Hilfetexten gegen die Messung: Tabellen aus den Rohzeilen, Zählungen über das ganze Raster, Gegenläufe.

Die Zellen sind aus den Rohzeilen (ganze Zahlen) nachrechenbar; Gegenläufe nutzen Bänder, weil Posterior-Sampling an Rundungen der Plattform hängt."""

import csv
import importlib.util
import json
import math
from pathlib import Path

import pytest

import vbe_constants as C
import vbe_evaluation as E
import vbe_texte as T
from ek_mess import median
from ek_raster import AUFGABEN, FEST, einzellauf

ROOT = Path(__file__).resolve().parent.parent
ROH = E.lies_roh()
ZELL = E.lies_zellen()
WAHL = E.lies_wahl()
README = (ROOT / "README.md").read_text(encoding="utf-8")


def raster(welt):
    return {(k, m): E.raster_zelle(ZELL, welt, k, m) for k in C.KAPPA for m in C.MU}


def rmax(welt):
    return E.vergleich(ZELL, welt, "rmax")["median"]


def psrl_abgestimmt(welt):
    return T.psrl_abgestimmt(ZELL, WAHL, welt)


# --- die vorgerechneten Dateien ---------------------------------------------------------------------------------------------------

def test_zellen_sind_aus_den_rohzeilen_nachgerechnet():
    with open(ROOT / C.ZELLEN_DATEI, encoding="utf-8", newline="") as f:
        datei = list(csv.DictReader(f))
    assert datei == E.zellen(ROH)


def test_jede_zelle_hat_dreissig_laeufe_auf_den_messseeds():
    gruppen = {}
    for z in ROH:
        gruppen.setdefault((z["teil"], z["aufgabe"], z["verfahren"], z["cfg"]), []).append(z["seed"])
    for schluessel, seeds in gruppen.items():
        teil = schluessel[0]
        if teil.startswith("tune"):
            assert set(seeds) <= set(C.SEEDS_ABSTIMMEN) and len(seeds) == len(set(seeds)), schluessel
        else:
            assert sorted(seeds) == list(C.SEEDS_MESSEN), schluessel


def test_raster_ist_vollstaendig():
    assert len(C.KAPPA) * len(C.MU) == 77
    for welt in C.WELTEN:
        assert len(raster(welt)) == 77


def test_budgets_stammen_aus_der_gemeinsamen_reihe():
    assert AUFGABEN["lager2"][1] == 100_000 and AUFGABEN["gang12"][1] == 200_000 and C.LAUF_BUDGET == 100_000
    for z in ROH:
        assert z["budget"] == AUFGABEN[z["aufgabe"]][1]


def test_abstimmung_ist_aus_den_abstimmlaeufen_nachgestellt():
    for aufgabe, verfahren_liste in C.VERGLEICH.items():
        for verfahren in verfahren_liste:
            cfg, md, nie = E.waehle(ROH, aufgabe, verfahren)
            assert WAHL[aufgabe][verfahren]["cfg"] == cfg, (aufgabe, verfahren)
            assert WAHL[aufgabe][verfahren]["nie_abstimmen"] == nie
    for welt in (*C.WELTEN, "lager2s"):
        cfg, _, nie = E.waehle(ROH, welt, "psrl")
        assert WAHL[welt]["psrl"]["cfg"] == cfg, welt


def test_rmax_nur_nach_median_ist_nachgestellt():
    for welt in C.WELTEN:
        cfg = E.waehle_nach_median(ROH, welt)
        assert E.finde(ZELL, "rmax_median", welt, "rmax")["cfg"] == E.schluessel(cfg)


def test_stelle_des_fest_in_der_reihe_genannten_vorwissens():
    assert FEST["psrl"][1] == dict(at=1e-4, ra=0.001, rb=0.999, regel="tsde")


# --- Gegenläufe (Band, weil Rundungen der Plattform zählen) ---------------------------------------------------------------------

@pytest.mark.slow
@pytest.mark.parametrize("welt,verfahren", [("gang12", "rmax"), ("gang12", "opt"), ("lager2", "rmax")])
def test_vergleichslaeufe_kommen_wieder_heraus(welt, verfahren):
    cfg = WAHL[welt][verfahren]["cfg"]
    spec, budget = AUFGABEN[welt]
    werte = [einzellauf(verfahren, cfg, spec, s, budget)["geloest_nach"] for s in C.SEEDS_MESSEN]
    soll = E.vergleich(ZELL, welt, verfahren)["median"]
    assert 0.9 * soll <= median(werte) <= 1.1 * soll


@pytest.mark.slow
@pytest.mark.parametrize("welt,kappa,mu,anzahl", [("gang12", 1e-3, 0.99, 30), ("lager2", 1e-3, 1e-3, 5)])
def test_psrl_zellen_kommen_wieder_heraus(welt, kappa, mu, anzahl):
    spec, budget = AUFGABEN[welt]
    cfg = E.psrl_cfg(kappa, mu)
    seeds = C.SEEDS_MESSEN[:anzahl]
    werte = [einzellauf("psrl", cfg, spec, s, budget)["geloest_nach"] for s in seeds]
    roh = [z["geloest_nach"] for z in ROH if z["teil"] == "raster" and z["aufgabe"] == welt and z["cfg"] == E.schluessel(cfg) and z["seed"] in seeds]
    assert len(roh) == anzahl
    assert 0.65 * median(roh) <= median(werte) <= 1.5 * median(roh)


# --- Tabellen im README --------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("tabelle", ["vergleich", "median", "uebertrag", "standard"])
def test_tabellen_im_readme_stimmen_mit_den_daten(tabelle):
    fn = {"vergleich": T.vergleich_tabelle, "median": T.median_tabelle, "uebertrag": T.uebertrag_tabelle, "standard": T.standard_tabelle}[tabelle]
    assert fn(ZELL, WAHL) in README


# --- Sätze im README und in der App ----------------------------------------------------------------------------------------------

def lager(mu, kappa=1e-3, welt="lager2"):
    return E.raster_zelle(ZELL, welt, kappa, mu)


def test_kernaussage():
    lang, selten = lager(0.99), lager(1e-3)
    assert (lang["median_treffer"], lang["median"]) == (169, 5834)
    assert (selten["median_treffer"], selten["median"]) == (257, 372.5)
    assert min(C.MU, key=lambda m: lager(m)["median_treffer"]) == 0.99
    assert min(C.MU, key=lambda m: lager(m)["median"]) == 0.001
    assert lager(0.99, welt="gang12")["median"] == 104.5 and lager(1e-3, welt="gang12")["median"] == 584
    for text in ("Median 169 Schritte", "nach 5 834 Schritten gelöst", "findet sie später (257)", "nach 372,5 Schritten", "104,5 Schritte; μ = 0,001: 584"):
        assert text in README, text


def test_spanne_im_lager_und_gang():
    assert T.spanne_tabelle(ZELL) in README
    lager2 = raster("lager2")
    k = E.zaehle_karte(lager2, rmax("lager2"))
    assert (k["median_beste"], k["median_schlechteste"]) == (303, 19016) and f"{19016 / 303:.1f}" == "62.8"
    for kappa in C.KAPPA[:-1]:
        assert min(C.MU, key=lambda m: (lager2[(kappa, m)]["median"], lager2[(kappa, m)]["nie"])) <= 3e-3, kappa
    zeile_eins = [lager2[(1.0, m)]["median"] for m in C.MU]
    assert (min(zeile_eins), max(zeile_eins)) == (15596.5, 19016)
    gang = raster("gang12")
    for kappa in C.KAPPA:
        assert min(C.MU, key=lambda m: (gang[(kappa, m)]["median"], gang[(kappa, m)]["nie"])) in (0.9, 0.99), kappa
    assert max(E.raster_zelle(ZELL, "gang12", C.KAPPA_REITER1, m)["median_danach"] for m in C.MU) == 13
    for text in ("von 303 bis 19 016 Schritten, das 62,8-Fache", "zwischen 15 596,5 und 19 016", "höchstens 13 Schritte im Median"):
        assert text in README, text


def test_vergleich_mit_rmax_und_mbie():
    assert psrl_abgestimmt("lager2")["median"] / rmax("lager2") == pytest.approx(1.2, abs=0.05)
    assert psrl_abgestimmt("gang12")["median"] / rmax("gang12") == pytest.approx(1.2, abs=0.05)
    for welt in ("gang12p", "lager2p"):
        p, r, mb = psrl_abgestimmt(welt)["median"], rmax(welt), E.vergleich(ZELL, welt, "mbie")["median"]
        assert mb < p < r
        assert psrl_abgestimmt(welt)["nie"] == 0
    assert psrl_abgestimmt("gang12p")["median"] == 268 and E.vergleich(ZELL, "gang12p", "opt")["median"] == 253.5
    mb = E.vergleich(ZELL, "gang12p", "mbie")
    assert (mb["median"], mb["nie"]) == (186, 2) and E.vergleich(ZELL, "lager2p", "mbie")["median"] == 311
    for text in ("268 gegen 630 im Gang, 438,5 gegen 747 im Lager", "(186 mit 2 Läufen ohne Lösung; 311)", "auf den Mess-Seeds 268 gegen 253,5"):
        assert text in README, text
    assert T.gewaehlt_satz(WAHL) in README
    assert min(k for k in C.KAPPA if k != "1/S") == 1e-6 == WAHL["lager2"]["psrl"]["cfg"]["at"]


def test_rmax_nur_nach_median():
    g, lg = E.finde(ZELL, "rmax_median", "gang12p", "rmax"), E.finde(ZELL, "rmax_median", "lager2p", "rmax")
    assert (g["median"], g["nie"]) == (288.5, 13) and (lg["median"], lg["nie"]) == (514, 6)
    for welt, z in (("gang12p", g), ("lager2p", lg)):
        assert z["median"] < rmax(welt) and z["nie"] > E.vergleich(ZELL, welt, "rmax")["nie"]
        assert psrl_abgestimmt(welt)["median"] < z["median"]
    for welt in ("gang12", "lager2"):
        z = E.finde(ZELL, "rmax_median", welt, "rmax")
        assert z["median"] == rmax(welt) and z["cfg"] == E.vergleich(ZELL, welt, "rmax")["cfg"]
    assert "nach 288,5 Schritten fertig, löst aber in 13 von 30" in README and "nach 514 Schritten bei 6 von 30" in README


def test_uebertrag_auf_groessere_lager():
    fest = T.uebertrag_zellen(ZELL)
    for aufgabe, faktor in (("lager3", 1.6), ("lager4", 1.8)):
        assert fest[aufgabe]["median"] / rmax(aufgabe) == pytest.approx(faktor, abs=0.05)
    assert T.uebertrag_satz(ZELL, WAHL) in README
    gut = T.uebertrag_cfg(ZELL, WAHL)
    assert (gut["lager3"]["median"], gut["lager4"]["median"]) == (570.5, 846.5)
    assert "das 1,6- und 1,8-Fache von R-Max" in README


@pytest.mark.parametrize("welt,faktor", [("lager2", "16,6"), ("lager2p", "14,2"), ("gang12", "1,8"), ("gang12p", "1,7")])
def test_standard_ohne_abstimmen(welt, faktor):
    std = E.finde(ZELL, "standard", welt, "psrl", E.STANDARD)["median"]
    assert E.faktor(std, psrl_abgestimmt(welt)["median"]) == faktor
    assert f"das {faktor}-Fache" in README


def test_was_sonst_zaehlt():
    s = T.stell_zellen(ZELL, WAHL)
    soll = {"lager2": (303, 6001), "gang12": (107, 1056), "gang12p": (268, 901), "lager2p": (438.5, 3551)}
    for welt, (neu, fest) in soll.items():
        a, b = s["fest100"][welt]
        assert (a["median"], b["median"]) == (neu, fest) and b["median"] > a["median"]
    assert [s["n0"][v]["median"] for v in C.N0_PROBE] == [407.5, 387, 402, 506, 798.5]
    for welt, m in s["mittel"].items():
        verhaeltnis = m["abgestimmt"]["median_mittel"] / m["abgestimmt"]["median"] - 1
        assert -0.045 <= verhaeltnis <= 0.145, welt
    for welt, werte in (("lager2", (5021.5, 2140.5)), ("lager2p", (6211.5, 2603.5))):
        z = s["mittel"][welt]["standard"]
        assert (z["median"], z["median_mittel"]) == werte
    assert [(s["tie"][mu][0]["median"], s["tie"][mu][1]["median"]) for mu in C.TIE_PROBE_MU] == [(517.5, 498.5), (426.5, 418.5)]
    for text in ("6 001 statt 303", "1 056 statt 107", "901 statt 268", "3 551 statt 438,5", "407,5 / 387 / 402 / 506 / 798,5",
                 "zwischen −4 % und +14 %", "517,5 → 498,5", "426,5 → 418,5"):
        assert text in README, text


def test_hilfetexte_der_beispiele():
    lang, selten = lager(0.5), lager(3e-3)
    assert lang["median_treffer"] < selten["median_treffer"] and lang["median_danach"] > 10 * selten["median_danach"]
    assert selten["median_danach"] < 200
    assert lager(0.99, welt="gang12")["median_danach"] == 0
    assert lager(0.99, welt="gang12")["median_treffer"] < lager(3e-3, welt="gang12")["median_treffer"]


def test_grenzen_zur_groesse_von_mu_und_zum_standard():
    for welt in ("lager2", "lager2p"):
        m = raster(welt)
        for kappa in C.KAPPA[:-1]:
            assert min(C.MU, key=lambda x: (m[(kappa, x)]["median"], m[(kappa, x)]["nie"])) <= 3e-3, (welt, kappa)
    lo, hi = T.standard_faktoren(ZELL, WAHL)
    assert (E.dezimal(lo, 1), E.dezimal(hi, 1)) == ("1,7", "16,6")
    text = T.grenzen(ZELL, WAHL)
    assert "das 1,7- bis 16,6-Fache" in text and "im Gang ohne Rutschen gewinnt großes μ" in text
    assert "im Gang ohne Rutschen gewinnt großes μ" in README


def test_rastergroessen():
    assert [len(E.raster_von(v, "lager2")) for v in ("psrl", "rmax", "mbie", "opt", "eps")] == [77, 13, 18, 24, 32]
    assert len(E.raster_von("psrl", "lager2s")) == 15
    assert T.raster_satz() in README and T.raster_satz() in T.fachteil(ZELL, WAHL)


def test_feste_einstellung_ist_nicht_die_abgestimmte():
    fest, gut = FEST["psrl"][1], WAHL["lager2"]["psrl"]["cfg"]
    assert (fest["at"], gut["at"]) == (1e-4, 1e-6) and fest["ra"] == gut["ra"] == 0.001
    assert "nicht die hier abgestimmte" in README and "nicht die hier abgestimmte" in T.fachteil(ZELL, WAHL)


def test_messwerkzeug_ergaenzt_nur_fehlende_laeufe_und_rechnet_mit_neu_alles(monkeypatch):
    spec = importlib.util.spec_from_file_location("vbe_messen", ROOT / "tools" / "vbe_messen.py")
    messen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(messen)
    assert messen.befehl([]) == ("alles", False) and messen.befehl(["alles", "--neu"]) == ("alles", True)
    for falsch in (["quatsch"], ["tabellen", "--neu"], ["roh", "alles"]):
        with pytest.raises(SystemExit):
            messen.befehl(falsch)
    da = next(z for z in ROH if z["teil"] == "raster")
    monkeypatch.setattr(messen, "alte_zeilen", lambda: [da])
    auftrag = ("psrl", da["teil"], da["aufgabe"], json.loads(da["cfg"]), da["seed"])
    messen.laufen([auftrag], pool=None, stufe=1)          # vorhanden: nichts zu rechnen, der Pool wird nicht gebraucht
    assert "alles --neu" in README


def test_formel_im_fachteil():
    assert (1 + 1 / 50) / (1 + 50 * (1 / 50)) == pytest.approx(51 / 100)
    text = T.fachteil(ZELL, WAHL)
    assert "51/100" in text and T.ziehungen_satz(ZELL) in text and T.spanne_tabelle(ZELL) in text
