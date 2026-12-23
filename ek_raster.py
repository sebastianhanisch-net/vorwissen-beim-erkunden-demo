"""Gemeinsame Aufgaben, Raster und feste Einstellungen der Reihe "Erkunden".

Damit dieselbe Zelle in zwei Demos dieselbe Zahl hat: Wer eine dieser Aufgaben misst, nimmt Aufgabe, Budget, Raster und
`ek_mess.abstimmen_sicher` (Seeds 1100-1129) von hier und misst auf 3000-3029. Ein Raster zu erweitern ist erlaubt, dann gilt
die erweiterte Zahl und wird genannt."""
from ek_mess import lauf
from ek_bonus import bonus_lauf
from ek_mbie import mbie_lauf

AUFGABEN = {
    "gang12": (("gang", 12, 0.0), 200_000),
    "gang12p": (("gang", 12, 0.1), 200_000),
    "lager2": (("lager", 2, 0.0, False, False), 100_000),
    "lager2p": (("lager", 2, 0.1, False, False), 100_000),
    "lager3": (("lager", 3, 0.0, False, False), 100_000),
    "lager2s": (("lager", 2, 0.0, True, False), 100_000),
    "gang16p": (("gang", 16, 0.1), 200_000),
    "gang12p2": (("gang", 12, 0.2), 200_000),
    "lager2sp": (("lager", 2, 0.1, True, False), 100_000),
    "lager2p2": (("lager", 2, 0.2, False, False), 100_000),
    "lager4": (("lager", 4, 0.0, False, False), 100_000),
    "lager3p": (("lager", 3, 0.1, False, False), 100_000),
    "lager4p": (("lager", 4, 0.1, False, False), 100_000),
}
ALPHA = (1.0, 0.5, 0.3, 0.1)
Q0 = (1.0, 3.0, 0.3, 10.0, 30.0, 100.0)
RASTER = {
    "eps": [dict(alpha=a, eps=e) for a in ALPHA for e in (1.0, 0.5, 0.2, 0.1, 0.7, 0.3, 0.03, 0.01)],
    "opt": [dict(alpha=a, q0=q) for a in ALPHA for q in Q0],
    "zahl": [dict(alpha=a, q0=q, beta=b) for a in ALPHA for q in Q0 for b in (0.001, 0.01, 0.1)],
    "zeit": [dict(alpha=a, q0=q, beta=b) for a in ALPHA for q in (1.0, 3.0, 0.3, 10.0) for b in (0.01, 0.03, 0.1, 0.3)],
    "wahl": [dict(alpha=a, q0=q, cw=c) for a in ALPHA for q in (1.0, 3.0, 10.0) for c in (0.1, 1.0, 10.0)],
    "rmax": [dict(m=m) for m in (1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 16, 24, 32)],
    "mbie": [dict(m=m, beta=b) for m in (1, 2, 4, 8, 16, 32) for b in (0.1, 0.01, 1.0)],
}
FEST = {
    "eps1": ("eps", dict(alpha=1.0, eps=1.0)),
    "opt": ("opt", dict(alpha=1.0, q0=1.0)),
    "zahl": ("zahl", dict(alpha=1.0, q0=1.0, beta=0.001)),
    "rmax1": ("rmax", dict(m=1)),
    "rmax8": ("rmax", dict(m=8)),
    "rmax32": ("rmax", dict(m=32)),
    "mbie1": ("mbie", dict(m=1, beta=0.1)),
    "mbie16": ("mbie", dict(m=16, beta=0.1)),
    "mbie32": ("mbie", dict(m=32, beta=0.1)),
    "mbie64": ("mbie", dict(m=64, beta=0.1)),
    "mbie128": ("mbie", dict(m=128, beta=0.1)),
    "psrl": ("psrl", dict(at=1e-4, ra=0.001, rb=0.999, regel="tsde")),
}


def einzellauf(verf, cfg, spec, seed, budget):
    """verf: eps | opt | rmax | psrl (Kern) und zahl | zeit | wahl | mbie (Zusatzmodule)."""
    if verf == "zahl" or verf == "wahl":
        return bonus_lauf(spec, seed, budget, **cfg)
    if verf == "zeit":
        return bonus_lauf(spec, seed, budget, zeit=True, **cfg)
    if verf == "mbie":
        return mbie_lauf(spec, seed, budget, cfg["m"], cfg["beta"])
    return lauf(verf, cfg, spec, seed, budget)
