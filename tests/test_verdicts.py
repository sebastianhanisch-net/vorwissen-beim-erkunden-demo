"""Verdikte an von Hand gesetzten Zellen: Art, Schwellen und jede Zahl im Text."""

import math

import vbe_constants as C
import vbe_evaluation as E


def zelle(median, treffer=100.0, danach=50.0, nie=0, n=30):
    return dict(median=median, median_treffer=treffer, median_danach=danach, nie=nie, n=n)


def test_suchen_erfolg_bis_zum_anderthalbfachen_von_rmax_einschliesslich():
    art, text = E.verdict_suchen(zelle(150.0), 100.0, 0.001)
    assert art == "success"
    assert "μ = 0,001" in text and "erste Belohnung kommt nach 100 Schritten" in text and "noch 50 Schritte" in text
    assert "Zusammen (Median) 150 Schritte; R-Max braucht 100." in text
    assert E.verdict_suchen(zelle(151.0), 100.0, 0.001)[0] == "info"


def test_suchen_mit_ausfaellen_ist_eine_warnung():
    art, text = E.verdict_suchen(zelle(150.0, nie=3), 100.0, 0.5)
    assert art == "warning" and "3 von 30 Läufen ohne Lösung" in text
    art, text = E.verdict_suchen(zelle(math.inf, nie=16), 100.0, 0.5)
    assert art == "warning" and "Mindestens die Hälfte der 30 Läufe" in text


def test_zeile_nennt_fruehesten_fund_und_schnellste_loesung():
    zeile = {0.001: zelle(300.0, treffer=250.0), 0.5: zelle(4000.0, treffer=150.0), 0.99: zelle(6000.0, treffer=190.0)}
    art, text = E.verdict_zeile(zeile, "lager2")
    assert art == "info"
    assert "am frühesten findet μ = 0,5 (nach 150 Schritten)" in text
    assert "am schnellsten gelöst ist μ = 0,001 (nach 300, erste Belohnung nach 250)" in text
    assert text.endswith("Gemessen an 30 Läufen; kleine Abstände zwischen benachbarten μ können Zufall sein.")
    gleich = {0.001: zelle(300.0, treffer=100.0), 0.5: zelle(4000.0, treffer=150.0)}
    assert "μ = 0,001 findet die erste Belohnung am frühesten (nach 100 Schritten)" in E.verdict_zeile(gleich, "gang12")[1]


def test_zaehle_karte_und_verdikt():
    matrix = {(1e-4, 0.001): zelle(300.0), (1e-4, 0.5): zelle(3000.0, nie=2), (1.0, 0.001): zelle(1500.0), (1.0, 0.5): zelle(450.0)}
    k = E.zaehle_karte(matrix, 300.0)
    assert k["n"] == 4 and k["beste"] == (1e-4, 0.001) and k["schlechteste"] == (1e-4, 0.5)
    assert k["unter"] == 2 and k["mit_ausfall"] == 1 and k["ohne_median"] == 0          # 300 und 450 <= 1,5 * 300
    art, text = E.verdict_karte(k, 300.0)
    assert art == "info"
    assert "κ = 0,0001, μ = 0,001) braucht 300 Schritte" in text and "das 10,0-Fache" in text
    assert "2 von 4 Zellen bleiben unter dem 1,5-Fachen von R-Max (300 Schritte)" in text
    assert "In 1 Zellen findet mindestens ein Lauf keine Lösung." in text


def test_karte_mit_ungeloester_zelle():
    matrix = {(1e-4, 0.001): zelle(300.0), (1.0, 0.5): zelle(math.inf, nie=20)}
    k = E.zaehle_karte(matrix, 300.0)
    assert k["ohne_median"] == 1
    assert "löst bei mindestens der Hälfte der Läufe nicht" in E.verdict_karte(k, 300.0)[1]


def test_verdikt_eines_laufs():
    art, text = E.verdict_lauf(None, None, 100_000, 3000)
    assert art == "warning" and "100 000 Schritten keine einzige Belohnung" in text
    art, text = E.verdict_lauf(1234, None, 100_000, 3001)
    assert art == "warning" and "erste Belohnung nach 1 234 Schritten" in text and "nicht gelöst" in text
    art, text = E.verdict_lauf(12, 340, 100_000, 3002)
    assert art == "info" and "Zufalls-Seed 3002" in text and "gelöst nach 340 Schritten" in text


def test_zahlen_schreiben():
    assert E.tausend(1234567) == "1 234 567"
    assert E.schritte(math.inf) == "nie" and E.schritte(1234.5) == "1 234,5" and E.schritte(342.0) == "342"
    assert [E.mu_text(m) for m in (1e-5, 3e-3, 0.5, 0.99)] == ["0,00001", "0,003", "0,5", "0,99"]
    assert [E.kappa_text(k) for k in (1e-6, 1e-4, "1/S", 1.0)] == ["0,000001", "0,0001", "1/S", "1"]
    assert E.faktor(15488.0, 330.0) == "46,9"
    assert E.ausfall_text(0) == "kein Lauf ohne Lösung" and E.ausfall_text(2) == "2 von 30 Läufen ohne Lösung"
    assert C.MAL_RMAX == 1.5
