"""Verallgemeinerter Q-Lerner: Startwert, Bonus in der Belohnung (Zähler oder Zeit), Bonus bei der Aktionswahl, ε. Gang und Lager.

Aufbau und Zählart wie ek_lerner.q_lauf, dieselben Ströme. Mit cw = None und beta = 0 ist er bitgleich zum Kern (test_zusatz.py).
  beta : Bonus beta/sqrt(N) wird zur Belohnung addiert (N zählt den laufenden Besuch mit), wie im Kern bonus="zahl".
  cw   : Bonus nur bei der Aktionswahl: gewählt wird argmax Q(s,a) + cw/sqrt(N(s,a)); N = 0 zählt als unendlich (Unprobiertes zuerst).
  zeit : der Belohnungsbonus ist beta/sqrt(t+1) (t = Schritt ab 0), unabhängig vom Zustand: Kontrolle "nur Abklingen, kein Zählen"."""
import math

from ek_welt import GAMMA, SCHWELLE, STROM_EPS, STROM_TIE, STROM_ZUFALL, STROM_RUTSCH, STROM_FLACKER
from ek_lerner import _standard_quelle, BLOCK
from ek_mess import welt

INF = float("inf")


def bonus_lauf(spec, seed, budget, alpha, q0=0.0, beta=0.0, cw=None, eps=0.0, zeit=False):
    w = welt(spec, seed)
    S, A, p = w.S, w.A, w.p
    nxt, rew, alt, flk, korrekt = w.nxt, w.rew, w.alt, w.flacker, w.korrekt
    quelle = _standard_quelle(seed)
    Q = [[q0] * A for _ in range(S)]
    N = [[0] * A for _ in range(S)]
    if korrekt is not None:
        gut, offen = [False] * S, S
    else:
        sig = [(1 << A) - 1] * S
        dirty, naechste, stand = True, 10, False
        ziel_wert = SCHWELLE * w.vstern()
    geloest = treffer = geloest_nach = None
    s, t, fertig = w.start, 0, False
    nflk = len(flk)
    mit_eps = eps > 0.0
    while t < budget and not fertig:
        n = min(BLOCK, budget - t)
        u_tie = quelle(STROM_TIE, t, n).tolist()
        u_eps = quelle(STROM_EPS, t, n).tolist() if mit_eps else None
        u_zuf = quelle(STROM_ZUFALL, t, n).tolist() if mit_eps else None
        u_rut = quelle(STROM_RUTSCH, t, n).tolist() if p > 0 else None
        u_flk = quelle(STROM_FLACKER, t, n).tolist() if nflk else None
        for i in range(n):
            qs = Q[s]
            if mit_eps and u_eps[i] < eps:
                a = int(u_zuf[i] * A)
            else:
                if cw is None:
                    wahl = qs
                else:
                    ns = N[s]
                    wahl = [INF if ns[j] == 0 else qs[j] + cw / math.sqrt(ns[j]) for j in range(A)]
                m = max(wahl)
                if wahl.count(m) == 1:
                    a = wahl.index(m)
                else:
                    beste = [j for j in range(A) if wahl[j] == m]
                    a = beste[int(u_tie[i] * len(beste))]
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
            N[s][a] += 1
            if beta:
                r += beta / math.sqrt(t + 1 if zeit else N[s][a])
            qs[a] += alpha * (r + GAMMA * max(Q[s2]) - qs[a])
            if korrekt is not None:
                k = korrekt[s]
                ok = qs[k] > qs[1 - k]
                if ok != gut[s]:
                    gut[s] = ok
                    offen += -1 if ok else 1
                jetzt = offen == 0
            else:
                m = max(qs)
                maske = 0
                for j in range(A):
                    if qs[j] == m:
                        maske |= 1 << j
                if maske != sig[s]:
                    sig[s] = maske
                    dirty = True
                jetzt = False
                if t + 1 >= naechste and geloest_nach is None:
                    naechste = t + 1 + max(10, (t + 1) // 100)
                    if dirty:
                        stand = w.wert_maske(sig) >= ziel_wert
                        dirty = False
                    jetzt = stand
            if jetzt:
                if geloest is None:
                    geloest = t + 1
                if treffer is not None and geloest_nach is None:
                    geloest_nach = t + 1
                    fertig = True
                    t += 1
                    break
            s = s2
            t += 1
    return {"geloest": geloest, "treffer": treffer, "geloest_nach": geloest_nach, "schritte": t}
