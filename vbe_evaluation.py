"""Auswertung der Messdaten (reine Funktionen) und die Sätze der App zu den Ergebnissen.

Die Rohzeilen (eine je Lauf) stehen in `daten/vbe_roh.csv`; `zellen()` fasst sie zu Medianen zusammen, `waehle()` wiederholt das Abstimmen mit dem
Kriterium der Reihe (erst die wenigsten Läufe ohne Lösung, dann der kleinste Median)."""

import csv
import json
import math
from pathlib import Path

import vbe_constants as C
from ek_mess import abstimmen_sicher, median
from ek_raster import RASTER

ROOT = Path(__file__).resolve().parent
ZAHLFELDER = ("geloest_nach", "geloest", "treffer", "ziehungen", "mittel_nach")
SPALTEN = ("teil", "aufgabe", "verfahren", "cfg", "seed", "budget", *ZAHLFELDER)


# --- Konfigurationen --------------------------------------------------------------------------------------------------------------

def psrl_cfg(kappa, mu, n0=1.0, regel="tsde"):
    """Vorwissen: kappa = Dirichlet-Parameter je Nachfolger, mu = erwartete Belohnung, n0 = a + b (Festigkeit)."""
    return dict(at=kappa, ra=mu * n0, rb=(1.0 - mu) * n0, regel=regel)


STANDARD = dict(at="1/S", ra=1.0, rb=1.0, regel="tsde")
DIFFUS = dict(at=1.0, ra=1.0, rb=1.0, regel="tsde")


def psrl_raster(kappas=C.KAPPA, mus=C.MU):
    return [psrl_cfg(k, m, C.N0) for k in kappas for m in mus]


def raster_von(verfahren, aufgabe):
    if verfahren == "psrl":
        if aufgabe == "lager2s":
            return psrl_raster(C.KAPPA_SCHLUESSEL, C.MU_SCHLUESSEL)
        return psrl_raster()
    return RASTER[verfahren]


def schluessel(cfg):
    return json.dumps(cfg, sort_keys=True)


# --- Lesen ------------------------------------------------------------------------------------------------------------------------

def _zahl(text):
    return None if text == "" else int(text)


def zahlen_zeilen(zeilen):
    """Rohzeilen aus Textfeldern (oder schon aus Zahlen) in Zahlen umsetzen; leer und None heißen „nicht erreicht“."""
    erg = []
    for z in zeilen:
        z = dict(z)
        z["seed"] = int(z["seed"])
        z["budget"] = int(z["budget"])
        for feld in ZAHLFELDER:
            z[feld] = None if z[feld] is None else _zahl(str(z[feld]))
        erg.append(z)
    return erg


def lies_roh(pfad=None):
    pfad = Path(pfad) if pfad else ROOT / C.ROH_DATEI
    with open(pfad, encoding="utf-8", newline="") as f:
        return zahlen_zeilen(csv.DictReader(f))


def _fz(x):
    """Median als Text für die Tabelle: leer = mindestens die Hälfte der Läufe hat es nicht geschafft."""
    if x == math.inf:
        return ""
    return str(int(x)) if x == int(x) else repr(float(x))


ZELLEN_SPALTEN = ("teil", "aufgabe", "verfahren", "cfg", "n", "nie", "median", "median_alt", "median_treffer", "median_danach", "nie_alt",
                  "median_ziehungen", "median_mittel", "nie_mittel")


def zellen(roh):
    """Je (teil, aufgabe, verfahren, cfg) eine Zeile mit Medianen über die Läufe. Abstimm-Läufe (teil = tune) bleiben außen vor."""
    gruppen = {}
    for z in roh:
        if z["teil"].startswith("tune"):
            continue
        gruppen.setdefault((z["teil"], z["aufgabe"], z["verfahren"], z["cfg"]), []).append(z)
    erg = []
    for (teil, aufgabe, verfahren, cfg), lauefe in sorted(gruppen.items()):
        nach = [z["geloest_nach"] for z in lauefe]
        danach = [None if z["geloest_nach"] is None else z["geloest_nach"] - z["treffer"] for z in lauefe]
        zieh = [z["ziehungen"] for z in lauefe if z["ziehungen"] is not None]
        mittel = [z["mittel_nach"] for z in lauefe]
        hat_mittel = teil == "mittel"
        erg.append(dict(
            teil=teil, aufgabe=aufgabe, verfahren=verfahren, cfg=cfg, n=str(len(lauefe)), nie=str(sum(v is None for v in nach)),
            median=_fz(median(nach)), median_alt=_fz(median([z["geloest"] for z in lauefe])),
            median_treffer=_fz(median([z["treffer"] for z in lauefe])), median_danach=_fz(median(danach)),
            nie_alt=str(sum(z["geloest"] is None for z in lauefe)),
            median_ziehungen=_fz(median(zieh)) if zieh else "",
            median_mittel=_fz(median(mittel)) if hat_mittel else "",
            nie_mittel=str(sum(v is None for v in mittel)) if hat_mittel else "",
        ))
    return erg


def lies_zellen(pfad=None):
    pfad = Path(pfad) if pfad else ROOT / C.ZELLEN_DATEI
    with open(pfad, encoding="utf-8", newline="") as f:
        erg = list(csv.DictReader(f))
    for z in erg:
        for feld in ("n", "nie", "nie_alt"):
            z[feld] = int(z[feld])
        z["nie_mittel"] = int(z["nie_mittel"]) if z["nie_mittel"] else None
        for feld in ("median", "median_alt", "median_treffer", "median_danach"):
            z[feld] = float(z[feld]) if z[feld] else math.inf
        for feld in ("median_ziehungen", "median_mittel"):
            z[feld] = float(z[feld]) if z[feld] else None
    return erg


def finde(zell, teil, aufgabe, verfahren="psrl", cfg=None):
    """Genau eine Zelle (cfg als dict oder schon als Schlüssel; None nur, wenn es eine einzige gibt)."""
    key = cfg if cfg is None or isinstance(cfg, str) else schluessel(cfg)
    treffer = [z for z in zell if z["teil"] == teil and z["aufgabe"] == aufgabe and z["verfahren"] == verfahren and (key is None or z["cfg"] == key)]
    if len(treffer) != 1:
        raise KeyError((teil, aufgabe, verfahren, key, len(treffer)))
    return treffer[0]


def raster_zelle(zell, aufgabe, kappa, mu):
    return finde(zell, "raster", aufgabe, "psrl", psrl_cfg(kappa, mu, C.N0))


def vergleich(zell, aufgabe, verfahren):
    return finde(zell, "vergleich", aufgabe, verfahren)


def waehle(roh, aufgabe, verfahren):
    """Abstimmen auf 1100-1129 aus den Rohzeilen nachstellen (dasselbe Kriterium wie in ek_mess.abstimmen_sicher). -> (cfg, Median, Ausfälle)."""
    daten = {(z["cfg"], z["seed"]): z for z in roh if z["teil"] == "tune" and z["aufgabe"] == aufgabe and z["verfahren"] == verfahren}
    return abstimmen_sicher(lambda cfg, seed: daten[(schluessel(cfg), seed)], raster_von(verfahren, aufgabe), C.SEEDS_ABSTIMMEN)


def waehle_nach_median(roh, aufgabe):
    """R-Max nur nach dem Median abgestimmt (kein Vorrang für Läufe ohne Lösung; bei Gleichstand weniger Ausfälle, dann Rasterreihenfolge)."""
    daten = {}
    for z in roh:
        if z["teil"] == "tune_median" and z["aufgabe"] == aufgabe:
            daten.setdefault(z["cfg"], []).append(z["geloest_nach"])
    raster = raster_von("rmax", aufgabe)

    def rang(i):
        werte = daten[schluessel(raster[i])]
        return median(werte), sum(v is None for v in werte), i

    return raster[min(range(len(raster)), key=rang)]


def lies_wahl(pfad=None):
    pfad = Path(pfad) if pfad else ROOT / C.WAHL_DATEI
    return json.loads(pfad.read_text(encoding="utf-8"))


# --- Zahlen und Namen schreiben ---------------------------------------------------------------------------------------------------

def tausend(n):
    return f"{int(n):,}".replace(",", " ")


def schritte(x):
    """Median in Schritten; unendlich = mindestens die Hälfte der Läufe ohne Lösung."""
    if x == math.inf:
        return "nie"
    return tausend(x) if x == int(x) else f"{int(x):,}".replace(",", " ") + ",5"


def dezimal(x, stellen=None):
    text = repr(float(x)) if stellen is None else f"{x:.{stellen}f}"
    if "e" in text:
        text = f"{x:.10f}".rstrip("0")
    if text.endswith(".0"):
        text = text[:-2]
    return text.replace(".", ",")


def mu_text(mu):
    return dezimal(mu)


def kappa_text(k):
    if k == "1/S":
        return "1/S"
    if k == 1e-6:
        return "0,000001"
    return dezimal(k)


def faktor(x, y):
    return f"{x / y:.1f}".replace(".", ",")


def ausfall_text(nie, n=30):
    return "kein Lauf ohne Lösung" if nie == 0 else f"{nie} von {n} Läufen ohne Lösung"


# --- Verdikte (reine Funktionen: (Art, Text)) -------------------------------------------------------------------------------------

def verdict_suchen(z, rmax_median, mu):
    """Reiter 1: die gewählte Stelle μ. `z` ist eine Rasterzelle."""
    kopf = f"μ = {mu_text(mu)}: "
    erst, danach, gesamt = z["median_treffer"], z["median_danach"], z["median"]
    if gesamt == math.inf:
        return "warning", kopf + f"Mindestens die Hälfte der {z['n']} Läufe findet die Lösung nicht."
    text = (kopf + f"Die erste Belohnung kommt nach {schritte(erst)} Schritten, danach braucht er noch {schritte(danach)} Schritte, "
            f"bis er gelöst hat (jeweils Median über {z['n']} Läufe). Zusammen (Median) {schritte(gesamt)} Schritte; "
            f"R-Max braucht {schritte(rmax_median)}.")
    if z["nie"]:
        return "warning", text + f" {ausfall_text(z['nie'], z['n'])}."
    if gesamt <= C.MAL_RMAX * rmax_median:
        return "success", text
    return "info", text


def verdict_zeile(zeile, welt):
    """Reiter 1: welches μ findet am schnellsten die erste Belohnung, welches am schnellsten die Lösung? `zeile`: {μ: Zelle}."""
    frueh = min(zeile, key=lambda m: (zeile[m]["median_treffer"], m))
    fertig = min(zeile, key=lambda m: (zeile[m]["median"], zeile[m]["nie"], m))
    a, b = zeile[frueh], zeile[fertig]
    name = C.WELT_NAMEN[welt]
    streuung = f" Gemessen an {a['n']} Läufen; kleine Abstände zwischen benachbarten μ können Zufall sein."
    if frueh == fertig:
        return "info", (f"{name}: μ = {mu_text(frueh)} findet die erste Belohnung am frühesten (nach {schritte(a['median_treffer'])} Schritten) "
                        f"und ist auch am schnellsten gelöst (nach {schritte(b['median'])})." + streuung)
    return "info", (f"{name}: die erste Belohnung am frühesten findet μ = {mu_text(frueh)} (nach {schritte(a['median_treffer'])} Schritten); "
                    f"am schnellsten gelöst ist μ = {mu_text(fertig)} (nach {schritte(b['median'])}, erste Belohnung nach {schritte(b['median_treffer'])})."
                    + streuung)


def zaehle_karte(matrix, rmax_median):
    """Kennzahlen über alle Zellen einer Karte. `matrix`: {(κ, μ): Zelle}."""
    beste = min(matrix, key=lambda k: (matrix[k]["median"], matrix[k]["nie"]))
    schlechteste = max(matrix, key=lambda k: (matrix[k]["median"], matrix[k]["nie"]))
    grenze = C.MAL_RMAX * rmax_median
    return dict(
        n=len(matrix), beste=beste, schlechteste=schlechteste,
        median_beste=matrix[beste]["median"], median_schlechteste=matrix[schlechteste]["median"],
        unter=sum(z["median"] <= grenze for z in matrix.values()),
        mit_ausfall=sum(z["nie"] > 0 for z in matrix.values()),
        ohne_median=sum(z["median"] == math.inf for z in matrix.values()),
    )


def verdict_karte(k, rmax_median):
    """Reiter 2: Zählung über die ganze Karte; `k` aus zaehle_karte."""
    bk, bm = k["beste"]
    sk, sm = k["schlechteste"]
    spanne = ""
    if k["median_schlechteste"] == math.inf:
        spanne = f"Die schlechteste Zelle (κ = {kappa_text(sk)}, μ = {mu_text(sm)}) löst bei mindestens der Hälfte der Läufe nicht."
    else:
        spanne = (f"Die schlechteste (κ = {kappa_text(sk)}, μ = {mu_text(sm)}) braucht {schritte(k['median_schlechteste'])}, "
                  f"das {faktor(k['median_schlechteste'], k['median_beste'])}-Fache.")
    text = (f"Die beste Zelle (κ = {kappa_text(bk)}, μ = {mu_text(bm)}) braucht {schritte(k['median_beste'])} Schritte (Median). {spanne} "
            f"{k['unter']} von {k['n']} Zellen bleiben unter dem 1,5-Fachen von R-Max ({schritte(rmax_median)} Schritte). "
            f"In {k['mit_ausfall']} Zellen findet mindestens ein Lauf keine Lösung.")
    return "info", text


def verdict_lauf(treffer, geloest_nach, budget, seed):
    """Reiter 3: ein einzelner Lauf."""
    if treffer is None:
        return "warning", f"Zufalls-Seed {seed}: in {tausend(budget)} Schritten keine einzige Belohnung. Ein einzelner Lauf ist kein Befund."
    if geloest_nach is None:
        return "warning", (f"Zufalls-Seed {seed}: erste Belohnung nach {tausend(treffer)} Schritten, aber in {tausend(budget)} Schritten nicht gelöst. "
                           "Ein einzelner Lauf ist kein Befund.")
    return "info", (f"Zufalls-Seed {seed}: erste Belohnung nach {tausend(treffer)} Schritten, gelöst nach {tausend(geloest_nach)} Schritten. "
                    "Ein einzelner Lauf ist kein Befund; die Mediane über 30 Läufe stehen in den anderen Reitern.")
