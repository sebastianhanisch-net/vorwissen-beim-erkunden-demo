"""Ein Lauf live, mit Besuchszählung. Der Kern (`ek_lerner.psrl_lauf`) rechnet unverändert; gezählt wird, indem jede Zeile der Nachfolgertabelle
`welt.nxt` bei jedem Zugriff ihren Zustand in eine Liste schreibt. Der Lauf greift je Schritt genau einmal auf `nxt[s][e]` zu."""

import vbe_evaluation as E
from ek_lerner import psrl_lauf
from ek_welt import STROM_WELT, ZUEGE, lager
from rw_rng import ganzzahl

RAUM, RAEUME = 5, 2
BREITE, HOEHE = RAEUME * RAUM + (RAEUME - 1), RAUM


class _Zeile(list):
    """Zeile der Nachfolgertabelle, die jeden Zugriff (= einen Schritt in diesem Zustand) notiert."""

    def __init__(self, werte, zustand, protokoll):
        super().__init__(werte)
        self.zustand, self.protokoll = zustand, protokoll

    def __getitem__(self, i):
        self.protokoll.append(self.zustand)
        return list.__getitem__(self, i)


def felder(seed):
    """Zustandsnummer -> Feld (x, y) des Lagers mit 2 Räumen ohne Schlüssel, dazu Tür, Start und Ziel (wie `ek_welt.lager` sie baut)."""
    tuer_y = int(ganzzahl(seed, STROM_WELT, 1, 0, RAUM))
    wand = {RAUM: tuer_y}
    start, ziel = (0, RAUM - 1), (BREITE - 1, 0)
    frei = [(x, y) for x in range(BREITE) for y in range(HOEHE) if (x not in wand or wand[x] == y) and (x, y) != ziel]
    return {"feld": frei, "tuer": (RAUM, tuer_y), "start": start, "ziel": ziel}


def lauf_mit_besuchen(kappa, mu, seed, budget, p=0.0):
    """Ein Lauf im Lager mit 2 Räumen. -> dict mit Ergebnis des Kerns, Besuchen je Zustand vor und nach der ersten Belohnung und Feldern."""
    w = lager(RAEUME, seed, p=p)
    w.vstern()                       # füllt den Zwischenspeicher des exakten Modells, bevor die Zeilen ersetzt werden
    protokoll = []
    w.nxt = [_Zeile(zeile, s, protokoll) for s, zeile in enumerate(w.nxt)]
    cfg = E.psrl_cfg(kappa, mu)
    if cfg["at"] == "1/S":
        cfg["at"] = 1.0 / w.S
    erg = psrl_lauf(w, seed, budget, **cfg)
    schnitt = erg["treffer"] if erg["treffer"] is not None else len(protokoll)
    vor, nach = [0] * w.S, [0] * w.S
    for i, s in enumerate(protokoll):
        (vor if i < schnitt else nach)[s] += 1
    return {"erg": erg, "vor": vor, "nach": nach, **felder(seed), "zuege": ZUEGE}
