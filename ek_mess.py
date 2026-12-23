"""Gemeinsames Messgerüst der Reihe „Erkunden“: Raster je Verfahren, Abstimmen, Messen, Kennzahlen, Ausgabe.

* Zählart: "gelöst" heißt geloest_nach (erstes Mal gelöst, nachdem die Belohnung schon gesehen wurde). Die Zählart "geloest" steht als zweite Zahl daneben.
* Seeds: Abstimmen 1100-1129 (abstimmen_sicher) bzw. 1100-1109 (abstimmen), Messen 3000-3029.
"""

import json
import math
import os
import sys
import time

os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np

from ek_welt import GAMMA, gang, lager
from ek_lerner import q_lauf, rmax_lauf, psrl_lauf

TUNE = list(range(1100, 1110))
MESS = list(range(3000, 3030))
ZAEHLART = "geloest_nach"

RASTER = {
    "eps": [dict(alpha=a, eps=e) for a in (1.0, 0.5, 0.3, 0.1) for e in (0.1, 0.03, 0.01, 0.2, 0.3, 0.5)],
    "opt": [dict(alpha=a, q0=q) for a in (1.0, 0.5, 0.3, 0.1) for q in (1.0, 0.3, 3.0, 10.0, 30.0, 100.0)],
    "zahl": [dict(alpha=a, beta=b, start=st) for st in ("opt", "null") for a in (1.0, 0.5, 0.1) for b in (0.1, 1.0, 0.01, 10.0)],
    "rmax": [dict(m=m) for m in (1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 24, 32)],
    "psrl": [dict(at=at, ra=ra, rb=rb, regel=rg) for rg in ("tsde", "fest100") for at in (0.01, "1/S", 1.0)
             for (ra, rb) in ((1.0, 1.0), (0.5, 0.5), (0.1, 1.0))],
    "fehler": [dict(alpha=a, beta=b, start=st, kappa=k) for st in ("opt", "null") for a in (1.0, 0.5) for b in (0.1, 0.01, 1.0) for k in (0.01, 1.0)],
}
RASTER["fortschritt"] = RASTER["fehler"]
RASTER["fenster"] = RASTER["fehler"]


def welt(spec, seed):
    """spec: ('gang', L, p) oder ('lager', k, p, schluessel, flackern)."""
    if spec[0] == "gang":
        return gang(spec[1], spec[2], seed)
    _, k, p, schl, flk = spec
    return lager(k, seed, p=p, schluessel=schl, flackern=flk)


def lauf(verfahren, cfg, spec, seed, budget, **mehr):
    w = welt(spec, seed)
    c = dict(cfg)
    if verfahren in ("eps", "opt"):
        return q_lauf(w, seed, budget, **c, **mehr)
    if verfahren in ("zahl", "fehler", "fortschritt", "fenster"):
        start = c.pop("start")
        groesste = c["beta"] * (math.log(w.S) if verfahren != "zahl" else 1.0)
        q0 = groesste / (1 - GAMMA) if start == "opt" else 0.0
        return q_lauf(w, seed, budget, q0=q0, bonus=verfahren, **c, **mehr)
    if verfahren == "rmax":
        return rmax_lauf(w, seed, budget, **c, **mehr)
    if verfahren == "psrl":
        if c["at"] == "1/S":
            c["at"] = 1.0 / w.S
        return psrl_lauf(w, seed, budget, **c, **mehr)
    raise ValueError(verfahren)


def median(werte):
    x = sorted(math.inf if v is None else v for v in werte)
    n = len(x)
    return (x[(n - 1) // 2] + x[n // 2]) / 2.0


def fz(x):
    if x is None or x == math.inf:
        return "nie"
    return f"{x:.0f}" if x >= 100 else f"{x:.1f}"


class Ausgabe:
    def __init__(self, name):
        self.ordner = os.path.join(os.path.dirname(os.path.abspath(sys.argv[0])), "aus")
        os.makedirs(self.ordner, exist_ok=True)
        self.name = name
        self.f = open(os.path.join(self.ordner, name + ".txt"), "w", encoding="utf-8")
        self.daten = {}
        self.t0 = time.time()

    def z(self, text=""):
        self.f.write(text + "\n")
        self.f.flush()
        print(text, flush=True)

    def schluss(self):
        self.z(f"Laufzeit gesamt: {time.time() - self.t0:.0f} s")
        with open(os.path.join(self.ordner, self.name + ".json"), "w", encoding="utf-8") as f:
            json.dump(self.daten, f)
        self.f.close()


def abstimmen(verfahren, spec, budget, raster=None, seeds=TUNE):
    """Beste Einstellung nach (Median der Schritte, Zahl der gelösten Läufe) auf den Abstimm-Seeds, Zählart geloest_nach.
    Abbruch einer Einstellung, sobald 5 von 10 Läufen nicht innerhalb des Dreifachen des besten Medians liegen.
    Gibt (Einstellung, Median, Zahl gelöst) zurück."""
    raster = raster or RASTER[verfahren]
    best = None
    for cfg in raster:
        kappe = budget
        if best is not None and best[0] < math.inf:
            kappe = min(budget, int(3 * best[0]) + 10)
        werte, fehl = [], 0
        for seed in seeds:
            g = lauf(verfahren, cfg, spec, seed, kappe)[ZAEHLART]
            werte.append(g)
            fehl += g is None
            if fehl >= (len(seeds) + 1) // 2 and best is not None and best[0] < math.inf:
                break
            if best is not None and best[0] == math.inf and fehl > len(seeds) - best[1]:
                break
        else:
            md = median(werte)
            n_gel = sum(v is not None for v in werte)
            summe = sum(v for v in werte if v is not None)
            if best is None or (md, -n_gel, summe) < (best[0], -best[1], best[3]):
                best = (md, n_gel, cfg, summe)
    return best[2], best[0], best[1]


TUNE_SICHER = list(range(1100, 1130))


def abstimmen_sicher(lauf_fn, raster, seeds=TUNE_SICHER, feld=ZAEHLART):
    """Kriterium der Reihe: zuerst die wenigsten Läufe ohne Lösung, dann der kleinste Median, dann die kleinere Summe.

    lauf_fn(cfg, seed) gibt das Ergebnis eines Laufs mit dem vollen Budget zurück. Das Budget wird bewusst nicht nach dem besten Median gekappt:
    sonst zählte ein langsamer, aber zuverlässiger Lauf als Ausfall. Abgebrochen wird nur, wenn eine Einstellung schon mehr Ausfälle hat als die beste.
    Gibt (Einstellung, Median, Zahl der Ausfälle) zurück."""
    best = None
    for cfg in raster:
        werte, fehl = [], 0
        for seed in seeds:
            g = lauf_fn(cfg, seed)[feld]
            werte.append(g)
            fehl += g is None
            if best is not None and fehl > best[0]:
                break
        else:
            schluessel = (fehl, median(werte), sum(v for v in werte if v is not None))
            if best is None or schluessel < best[:3]:
                best = schluessel + (cfg,)
    return best[3], best[1], best[0]


def messen(verfahren, cfg, spec, budget, seeds=MESS, **mehr):
    t0 = time.time()
    res = [lauf(verfahren, cfg, spec, s, budget, **mehr) for s in seeds]
    sek = (time.time() - t0) / len(seeds)
    return res, sek


def kennzahlen(res, feld=ZAEHLART):
    w = [r[feld] for r in res]
    gel = [v for v in w if v is not None]
    mittel = float(np.mean(gel)) if gel else math.inf
    se = float(np.std(gel, ddof=1) / math.sqrt(len(gel))) if len(gel) > 1 else 0.0
    return {"median": median(w), "nie": len(w) - len(gel), "n": len(w), "mittel": mittel, "se": se}


def zeile(name, cfg, res, sek):
    k = kennzahlen(res)
    kr = kennzahlen(res, "geloest")
    vor = sum(1 for r in res if r["geloest"] is not None and (r["treffer"] is None or r["geloest"] < r["treffer"]))
    tr = median([r["treffer"] for r in res])
    return (f"{name}: median={fz(k['median'])} nie={k['nie']}/{k['n']} mittel={fz(k['mittel'])}+-{k['se']:.0f} "
            f"| alte_Zaehlart median={fz(kr['median'])} nie={kr['nie']} | vor_Treffer_geloest={vor} treffer_median={fz(tr)} "
            f"| s/Lauf={sek:.3f} | cfg={cfg}")


def messen_und_zeile(aus, schluessel, verfahren, cfg, spec, budget, seeds=MESS, **mehr):
    res, sek = messen(verfahren, cfg, spec, budget, seeds, **mehr)
    aus.daten[schluessel] = {"verfahren": verfahren, "cfg": cfg, "spec": list(spec), "budget": budget, "seeds": [seeds[0], seeds[-1]],
                             "sek": sek, "res": res}
    aus.z(zeile(schluessel, cfg, res, sek))
    return res


def stimme_und_miss(aus, schluessel, verfahren, spec, budget, **kw):
    t0 = time.time()
    cfg, md, ng = abstimmen(verfahren, spec, budget, **kw)
    aus.z(f"  abgestimmt {schluessel}: {cfg} (Abstimm-Median {fz(md)}, gelöst {ng}/10, {time.time() - t0:.0f} s)")
    return cfg, messen_und_zeile(aus, schluessel, verfahren, cfg, spec, budget)


def steigung(xs, ys):
    """Kleinste-Quadrate-Steigung im doppelt logarithmischen Bild."""
    x = np.log(np.asarray(xs, float))
    y = np.log(np.asarray(ys, float))
    return float(np.polyfit(x, y, 1)[0])
