"""Erzeugt alle vorgerechneten Dateien der Demo neu.

    python tools/vbe_messen.py roh          # fehlende Läufe rechnen (drei Prozesse); vorhandene Zeilen bleiben, ein Abbruch wird fortgesetzt
    python tools/vbe_messen.py tabellen     # daten/vbe_zellen.csv und daten/vbe_abgestimmt.json aus den Rohzeilen
    python tools/vbe_messen.py alles        # beides
    python tools/vbe_messen.py alles --neu  # löscht daten/vbe_roh.csv und rechnet alle Läufe neu

Zählart, Seeds und Abstimmen wie in der ganzen Reihe: „gelöst“ erst, nachdem die Belohnung gesehen wurde; abgestimmt auf den Zufalls-Seeds
1100 bis 1129 (zuerst die wenigsten Läufe ohne Lösung, dann der kleinste Median), gemessen auf 3000 bis 3029. Ein voller Lauf dauert einige Stunden.
"""

import csv
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import ek_lerner  # noqa: E402
import vbe_constants as C  # noqa: E402
import vbe_evaluation as E  # noqa: E402
from ek_mess import abstimmen_sicher, lauf  # noqa: E402
from ek_raster import AUFGABEN, FEST, einzellauf  # noqa: E402

PROZESSE = 3
ROH = ROOT / C.ROH_DATEI


def zeile(teil, aufgabe, verfahren, cfg, seed, budget, erg):
    return dict(teil=teil, aufgabe=aufgabe, verfahren=verfahren, cfg=E.schluessel(cfg), seed=seed, budget=budget,
                geloest_nach=erg.get("geloest_nach"), geloest=erg.get("geloest"), treffer=erg.get("treffer"), ziehungen=erg.get("ziehungen"),
                mittel_nach=erg.get("geloest_mittel_nach"))


def psrl_lauf_fn(aufgabe, cfg, seed, **mehr):
    spec, budget = AUFGABEN[aufgabe]
    return lauf("psrl", cfg, spec, seed, budget, **mehr), budget


def rechne(auftrag):
    """Ein Auftrag -> (Liste von Rohzeilen, Sekunden, Auftrag)."""
    t0 = time.time()
    art = auftrag[0]
    if art == "psrl":
        _, teil, aufgabe, cfg, seed = auftrag
        mehr = {"mittel": True} if teil == "mittel" else {}
        if teil == "tie12":
            alt = ek_lerner.beste_masken

            def schmal(Q):
                m = Q.max(axis=1, keepdims=True)
                return ((Q >= m - 1e-12) << ek_lerner.np.arange(Q.shape[1])).sum(axis=1)

            ek_lerner.beste_masken = schmal
            try:
                erg, budget = psrl_lauf_fn(aufgabe, cfg, seed)
            finally:
                ek_lerner.beste_masken = alt
        else:
            erg, budget = psrl_lauf_fn(aufgabe, cfg, seed, **mehr)
        return [zeile(teil, aufgabe, "psrl", cfg, seed, budget, erg)], time.time() - t0, auftrag
    if art == "rmax_median":
        # R-Max ein zweites Mal, nur nach dem Median abgestimmt (ohne Vorrang für Läufe ohne Lösung)
        _, aufgabe = auftrag
        spec, budget = AUFGABEN[aufgabe]
        zeilen = [zeile("tune_median", aufgabe, "rmax", cfg, seed, budget, einzellauf("rmax", cfg, spec, seed, budget))
                  for cfg in E.raster_von("rmax", aufgabe) for seed in C.SEEDS_ABSTIMMEN]
        cfg = E.waehle_nach_median(E.zahlen_zeilen(zeilen), aufgabe)
        zeilen += [zeile("rmax_median", aufgabe, "rmax", cfg, seed, budget, einzellauf("rmax", cfg, spec, seed, budget))
                   for seed in C.SEEDS_MESSEN]
        return zeilen, time.time() - t0, auftrag
    # Vergleichsverfahren: abstimmen (mit dem Abbruch von abstimmen_sicher) und auf den Mess-Seeds messen
    _, aufgabe, verfahren = auftrag
    spec, budget = AUFGABEN[aufgabe]
    zeilen = []

    def fn(cfg, seed):
        erg = einzellauf(verfahren, cfg, spec, seed, budget)
        zeilen.append(zeile("tune", aufgabe, verfahren, cfg, seed, budget, erg))
        return erg

    cfg, _, _ = abstimmen_sicher(fn, E.raster_von(verfahren, aufgabe), C.SEEDS_ABSTIMMEN)
    for seed in C.SEEDS_MESSEN:
        zeilen.append(zeile("vergleich", aufgabe, verfahren, cfg, seed, budget, einzellauf(verfahren, cfg, spec, seed, budget)))
    return zeilen, time.time() - t0, auftrag


def alte_zeilen():
    return E.lies_roh(ROH) if ROH.exists() else []


def schluessel_zeile(z):
    return (z["teil"], z["aufgabe"], z["verfahren"], z["cfg"], z["seed"])


def laufen(auftraege, pool, stufe):
    vorhanden = {schluessel_zeile(z) for z in alte_zeilen()}
    fertige_vergleiche = {(z[1], z[2]) for z in vorhanden if z[0] == "vergleich" and z[2] != "psrl"}
    fertige_mediane = {z[1] for z in vorhanden if z[0] == "rmax_median"}
    offen = []
    for a in auftraege:
        if a[0] == "psrl":
            if (a[1], a[2], "psrl", E.schluessel(a[3]), a[4]) not in vorhanden:
                offen.append(a)
        elif a[0] == "rmax_median":
            if a[1] not in fertige_mediane:
                offen.append(a)
        elif (a[1], a[2]) not in fertige_vergleiche:
            offen.append(a)
    print(f"Stufe {stufe}: {len(offen)} von {len(auftraege)} Aufträgen offen", flush=True)
    if not offen:
        return
    neu = not ROH.exists()
    t0, langsam = time.time(), {}
    with open(ROH, "a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, E.SPALTEN, lineterminator="\n")
        if neu:
            w.writeheader()
        for i, (zeilen, sek, auftrag) in enumerate(pool.imap_unordered(rechne, offen, chunksize=1), 1):
            for z in zeilen:
                w.writerow({k: ("" if v is None else v) for k, v in z.items()})
            f.flush()
            if auftrag[0] == "psrl":
                langsam[auftrag[2]] = max(langsam.get(auftrag[2], (0, None)), (sek, auftrag[3:5]), key=lambda x: x[0])
            elif auftrag[0] == "vergleich":
                print(f"  Vergleich {auftrag[1]} {auftrag[2]} fertig nach {sek:.0f} s", flush=True)
            if i % 500 == 0:
                print(f"  {i}/{len(offen)} ({time.time() - t0:.0f} s)", flush=True)
    print(f"Stufe {stufe} fertig nach {time.time() - t0:.0f} s; langsamste PSRL-Läufe je Aufgabe: {langsam}", flush=True)


def stufe1():
    auftraege = [("vergleich", a, v) for a, vs in C.VERGLEICH.items() for v in vs]
    for aufgabe in C.WELTEN:
        for cfg in E.psrl_raster():
            for seed in (*C.SEEDS_ABSTIMMEN, *C.SEEDS_MESSEN):
                auftraege.append(("psrl", "tune" if seed in C.SEEDS_ABSTIMMEN else "raster", aufgabe, cfg, seed))
    for cfg in E.raster_von("psrl", "lager2s"):
        auftraege += [("psrl", "tune", "lager2s", cfg, seed) for seed in C.SEEDS_ABSTIMMEN]
    for seed in C.SEEDS_MESSEN:
        for aufgabe in C.WELTEN:
            auftraege.append(("psrl", "standard", aufgabe, E.STANDARD, seed))
            auftraege.append(("psrl", "diffus", aufgabe, E.DIFFUS, seed))
        for n0 in C.N0_PROBE:
            if n0 != C.N0:
                auftraege.append(("psrl", "n0", "lager2", E.psrl_cfg(C.N0_PROBE_KAPPA, C.N0_PROBE_MU, n0), seed))
        for aufgabe in ("lager3", "lager4"):
            auftraege.append(("psrl", "transfer", aufgabe, dict(FEST["psrl"][1]), seed))
    return auftraege


def stufe2():
    """Läufe, die von der abgestimmten Einstellung abhängen."""
    wahl = waehle_alle(alte_zeilen())
    auftraege = []
    for seed in C.SEEDS_MESSEN:
        auftraege.append(("psrl", "vergleich", "lager2s", wahl["lager2s"]["psrl"]["cfg"], seed))
        for aufgabe in C.WELTEN:
            gut = wahl[aufgabe]["psrl"]["cfg"]
            auftraege.append(("psrl", "fest100", aufgabe, dict(gut, regel="fest100"), seed))
            auftraege.append(("psrl", "mittel", aufgabe, gut, seed))
            auftraege.append(("psrl", "mittel", aufgabe, E.STANDARD, seed))
        auftraege.append(("psrl", "fest100", "lager2", E.psrl_cfg(C.N0_PROBE_KAPPA, C.N0_PROBE_MU, C.N0, "fest100"), seed))
        for mu in C.TIE_PROBE_MU:
            auftraege.append(("psrl", "tie12", "lager2", E.psrl_cfg(1e-4, mu), seed))
        auftraege.append(("psrl", "tie12", "lager2", wahl["lager2"]["psrl"]["cfg"], seed))
        if wahl["lager2"]["psrl"]["cfg"] != dict(FEST["psrl"][1]):
            for aufgabe in ("lager3", "lager4"):
                auftraege.append(("psrl", "transfer", aufgabe, wahl["lager2"]["psrl"]["cfg"], seed))
    gesehen, eindeutig = set(), []
    for a in auftraege:
        k = (a[1], a[2], E.schluessel(a[3]), a[4])
        if k not in gesehen:
            gesehen.add(k)
            eindeutig.append(a)
    return eindeutig + [("rmax_median", aufgabe) for aufgabe in C.WELTEN]


def waehle_alle(roh):
    wahl = {}
    paare = sorted({(z["aufgabe"], z["verfahren"]) for z in roh if z["teil"] == "tune"})
    for aufgabe, verfahren in paare:
        cfg, md, nie = E.waehle(roh, aufgabe, verfahren)
        wahl.setdefault(aufgabe, {})[verfahren] = {"cfg": cfg, "median_abstimmen": md, "nie_abstimmen": nie}
    return wahl


def sortiere():
    zeilen = alte_zeilen()
    zeilen.sort(key=lambda z: (z["teil"], z["aufgabe"], z["verfahren"], z["cfg"], z["seed"]))
    with open(ROH, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, E.SPALTEN, lineterminator="\n")
        w.writeheader()
        for z in zeilen:
            w.writerow({k: ("" if z[k] is None else z[k]) for k in E.SPALTEN})
    return zeilen


def roh_rechnen():
    ROH.parent.mkdir(exist_ok=True)
    with Pool(PROZESSE) as pool:
        laufen(stufe1(), pool, 1)
        laufen(stufe2(), pool, 2)
    print(f"{len(sortiere())} Rohzeilen", flush=True)


def tabellen():
    roh = sortiere()
    with open(ROOT / C.ZELLEN_DATEI, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, E.ZELLEN_SPALTEN, lineterminator="\n")
        w.writeheader()
        w.writerows(E.zellen(roh))
    wahl = waehle_alle(roh)
    (ROOT / C.WAHL_DATEI).write_text(json.dumps(wahl, indent=1, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(wahl, sort_keys=True), flush=True)


def befehl(argumente):
    """(Was, neu rechnen?) aus der Befehlszeile; unbekannte Angaben brechen ab, bevor etwas gelöscht wird."""
    neu = "--neu" in argumente
    rest = [a for a in argumente if a != "--neu"]
    was = rest[0] if rest else "alles"
    if len(rest) > 1 or was not in ("roh", "tabellen", "alles") or (neu and was == "tabellen"):
        raise SystemExit("Aufruf: vbe_messen.py [roh|tabellen|alles] [--neu] (--neu nicht mit tabellen)")
    return was, neu


if __name__ == "__main__":
    was, neu = befehl(sys.argv[1:])
    if neu:
        ROH.unlink(missing_ok=True)
    if was in ("roh", "alles"):
        roh_rechnen()
    if was in ("tabellen", "alles"):
        tabellen()
