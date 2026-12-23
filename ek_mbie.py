"""MBIE-EB (modellbasierter Zählbonus, Strehl 2007, Algorithmus 3, hier selbst gebaut) auf denselben Strömen wie der Kern.

Je Paar (s, a): die ersten m Erfahrungen bilden R^ und T^, danach eingefroren. Q(s,a) = R^ + γ Σ T^ max Q + β/√n (n <= m);
nie probiert: Q = Vmax = 1/(1-γ). Kein Deckel auf Vmax. Neu geplant wird nach jeder Beobachtung, die n erhöht (Politikiteration, warm gestartet).
Mit β = 0 und m = 1 ist das R-Max mit m = 1 (test_zusatz.py)."""
import math

import numpy as np

from ek_welt import SCHWELLE, STROM_TIE, STROM_RUTSCH, STROM_FLACKER, beste_masken, politik_iteration
from ek_lerner import _standard_quelle, BLOCK, VMAX
from ek_mess import welt


def mbie_lauf(spec, seed, budget, m, beta):
    w = welt(spec, seed)
    S, A, p = w.S, w.A, w.p
    nxt, rew, alt, flk, korrekt = w.nxt, w.rew, w.alt, w.flacker, w.korrekt
    quelle = _standard_quelle(seed)
    unbek = np.ones((S, A), dtype=bool)
    Ph = np.zeros((S, A, S))
    Rh = np.zeros((S, A))           # R^ + Bonus
    zahl = [[0] * A for _ in range(S)]
    nach = [[None] * A for _ in range(S)]
    rsum = [[0.0] * A for _ in range(S)]
    beste = [list(range(A)) for _ in range(S)]
    pol = None
    ziel_wert = SCHWELLE * w.vstern()
    geloest = treffer = geloest_nach = None
    stand = False
    voll = 0
    plaene = 0
    s, t, fertig = w.start, 0, False
    nflk = len(flk)
    while t < budget and not fertig:
        n = min(BLOCK, budget - t)
        u_tie = quelle(STROM_TIE, t, n).tolist()
        u_rut = quelle(STROM_RUTSCH, t, n).tolist() if p > 0 else None
        u_flk = quelle(STROM_FLACKER, t, n).tolist() if nflk else None
        for i in range(n):
            b = beste[s]
            a = b[0] if len(b) == 1 else b[int(u_tie[i] * len(b))]
            e = a
            if p > 0 and u_rut[i] < p:
                al = alt[a]
                e = al[int(u_rut[i] / p * len(al))]
            s2 = nxt[s][e]
            r = rew[s][e]
            if s2 < 0:
                s2 = flk[int(u_flk[i] * nflk)]
            if r and treffer is None:
                treffer = t + 1
            if zahl[s][a] < m:
                zahl[s][a] += 1
                c = zahl[s][a]
                d = nach[s][a]
                if d is None:
                    d = nach[s][a] = {}
                d[s2] = d.get(s2, 0) + 1
                rsum[s][a] += r
                unbek[s, a] = False
                voll += c == m
                for z, k in d.items():
                    Ph[s, a, z] = k / c
                Rh[s, a] = rsum[s][a] / c + beta / math.sqrt(c)
                plaene += 1
                _, Q, pol = politik_iteration(Ph, Rh, unbek, VMAX, pol)
                masken = beste_masken(Q)
                beste = [[j for j in range(A) if (mk >> j) & 1] for mk in masken.tolist()]
                if korrekt is not None:
                    stand = all(len(beste[x]) == 1 and beste[x][0] == korrekt[x] for x in range(S))
                else:
                    stand = w.wert_maske(masken) >= ziel_wert
            if stand:
                if geloest is None:
                    geloest = t + 1
                if treffer is not None and geloest_nach is None:
                    geloest_nach = t + 1
                    fertig = True
                    t += 1
                    break
            elif voll == S * A:
                fertig = True
                t += 1
                break
            s = s2
            t += 1
    return {"geloest": geloest, "treffer": treffer, "geloest_nach": geloest_nach, "schritte": t, "plaene": plaene}
