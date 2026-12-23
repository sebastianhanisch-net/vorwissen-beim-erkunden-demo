"""Lerner der Reihe: Q-Learning (ε-gierig, optimistisch, Zählbonus, Vorhersagefehler, Lernfortschritt), R-Max, PSRL.

"Gelöst": die gierige Politik (Gleichstand zufällig, also als Wahrscheinlichkeiten ausgewertet) erreicht exakt mindestens 95 % von V*(Start).
Jeder Lauf meldet: geloest (erstes Mal), treffer (erste Belohnung), geloest_nach (erstes Mal gelöst, nachdem die Belohnung schon gesehen wurde).
Alle Zahlen sind Schritte in der Umgebung (t+1)."""

import math

import numpy as np

from rw_rng import uniform
from ek_welt import (GAMMA, SCHWELLE, STROM_EPS, STROM_FLACKER, STROM_PSRL, STROM_RUTSCH, STROM_TIE, STROM_ZUFALL,
                     beste_masken, politik_iteration)

VMAX = 1.0 / (1.0 - GAMMA)
BLOCK = 4096


def _standard_quelle(seed):
    def q(strom, t0, n):
        return uniform(seed, strom, 0, np.arange(t0, t0 + n, dtype=np.uint64))
    return q


def q_lauf(w, seed, budget, alpha, eps=0.0, q0=0.0, beta=0.0, bonus=None, kappa=1.0, fenster=10,
           volle_laenge=False, quelle=None, spur=None):
    """Tabellarisches Q-Learning. bonus: None | 'zahl' (beta/sqrt(N)) | 'fehler' (-beta*ln p^) |
    'fortschritt' (beta * Abnahme des Vorhersagefehlers durch diese Beobachtung) | 'fenster' (beta * Abnahme des mittleren Fehlers je Paar)."""
    S, A, p = w.S, w.A, w.p
    nxt, rew, alt, flk, ist_flk, korrekt = w.nxt, w.rew, w.alt, w.flacker, w.ist_flacker, w.korrekt
    quelle = quelle or _standard_quelle(seed)
    Q = [[q0] * A for _ in range(S)]
    N = [[0] * A for _ in range(S)]
    TN = [[None] * A for _ in range(S)] if bonus in ("fehler", "fortschritt", "fenster") else None
    hist = [[None] * A for _ in range(S)] if bonus == "fenster" else None
    if korrekt is not None:
        gut, offen = [False] * S, S
    else:
        sig = [(1 << A) - 1] * S
        dirty, naechste, stand = True, 10, False
        ziel_wert = SCHWELLE * w.vstern()
    geloest = treffer = geloest_nach = None
    dezil = [0] * 10
    s = w.start
    t = 0
    nflk = len(flk)
    fertig = False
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
                m = max(qs)
                if qs.count(m) == 1:
                    a = qs.index(m)
                else:
                    beste = [j for j in range(A) if qs[j] == m]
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
            if bonus is not None:
                if bonus == "zahl":
                    N[s][a] += 1
                    r += beta / math.sqrt(N[s][a])
                else:
                    d = TN[s][a]
                    if d is None:
                        d = TN[s][a] = {}
                    nsa, c = N[s][a], d.get(s2, 0)
                    fehler = -math.log((c + kappa) / (nsa + kappa * S))
                    N[s][a] = nsa + 1
                    d[s2] = c + 1
                    if bonus == "fehler":
                        r += beta * fehler
                    elif bonus == "fortschritt":
                        r += beta * (fehler + math.log((c + 1 + kappa) / (nsa + 1 + kappa * S)))
                    else:
                        h = hist[s][a]
                        if h is None:
                            h = hist[s][a] = []
                        h.append(fehler)
                        if len(h) > 2 * fenster:
                            h.pop(0)
                        if len(h) < 2 * fenster:
                            r += beta * fehler
                        else:
                            r += beta * max(0.0, (sum(h[:fenster]) - sum(h[fenster:])) / fenster)
            qs[a] += alpha * (r + GAMMA * max(Q[s2]) - qs[a])
            if spur is not None:
                spur.append((t + 1, s, a, s2, r, qs[a]))
            if volle_laenge and ist_flk[s]:
                dezil[t * 10 // budget] += 1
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
                    if not volle_laenge:
                        fertig = True
                        t += 1
                        s = s2
                        break
            s = s2
            t += 1
    erg = {"geloest": geloest, "treffer": treffer, "geloest_nach": geloest_nach, "schritte": t, "updates": t}
    if volle_laenge:
        teil = budget / 10.0
        erg["flacker_dezil"] = [x / teil for x in dezil]
        erg["flacker_ende"] = dezil[9] / teil
    return erg


def vi_zaehlen(Ph, Rh, unbekannt, V, tol):
    """Wertiteration (warm gestartet) bis max |dV| < tol; gibt V und die Zahl der Durchläufe zurück."""
    sweeps = 0
    while True:
        Q = Rh + GAMMA * (Ph @ V)
        Q[unbekannt] = VMAX
        Vn = Q.max(axis=1)
        sweeps += 1
        if np.abs(Vn - V).max() < tol:
            return Vn, sweeps
        V = Vn


def rmax_lauf(w, seed, budget, m, zaehle_vi=(), quelle=None, spur=None):
    """R-Max: Paar unbekannt bis m Beobachtungen (dann eingefroren); unbekannt hat den Wert Vmax = 1/(1-gamma).
    Planung nach jedem neu bekannten Paar (exakte Politikiteration; zaehle_vi = Toleranzen, für die zusätzlich
    die Bellman-Aktualisierungen einer warm gestarteten Wertiteration gezählt werden, S*A je Durchlauf)."""
    S, A, p = w.S, w.A, w.p
    nxt, rew, alt, flk, korrekt = w.nxt, w.rew, w.alt, w.flacker, w.korrekt
    quelle = quelle or _standard_quelle(seed)
    unbek = np.ones((S, A), dtype=bool)
    bekannt = [[False] * A for _ in range(S)]
    Ph = np.zeros((S, A, S))
    Rh = np.zeros((S, A))
    zahl = [[0] * A for _ in range(S)]
    nach = [[None] * A for _ in range(S)]
    rsum = [[0.0] * A for _ in range(S)]
    beste = [list(range(A)) for _ in range(S)]
    pol = None
    V_vi = {tol: np.full(S, VMAX) for tol in zaehle_vi}
    upd = {tol: 0 for tol in zaehle_vi}
    upd_bei = {}
    ziel_wert = SCHWELLE * w.vstern()
    geloest = treffer = geloest_nach = None
    stand = False
    n_bekannt = 0
    plan = 0
    s = w.start
    t = 0
    nflk = len(flk)
    fertig = False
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
            if not bekannt[s][a]:
                zahl[s][a] += 1
                d = nach[s][a]
                if d is None:
                    d = nach[s][a] = {}
                d[s2] = d.get(s2, 0) + 1
                rsum[s][a] += r
                if zahl[s][a] >= m:
                    bekannt[s][a] = True
                    unbek[s, a] = False
                    n_bekannt += 1
                    for z, c in d.items():
                        Ph[s, a, z] = c / m
                    Rh[s, a] = rsum[s][a] / m
                    plan += 1
                    _, Q, pol = politik_iteration(Ph, Rh, unbek, VMAX, pol)
                    masken = beste_masken(Q)
                    beste = [[j for j in range(A) if (mk >> j) & 1] for mk in masken.tolist()]
                    for tol in zaehle_vi:
                        V_vi[tol], sw = vi_zaehlen(Ph, Rh, unbek, V_vi[tol], tol)
                        upd[tol] += sw * S * A
                    if korrekt is not None:
                        stand = all(len(beste[x]) == 1 and beste[x][0] == korrekt[x] for x in range(S))
                    else:
                        stand = w.wert_maske(masken) >= ziel_wert
                    if spur is not None:
                        spur.append((t + 1, s, a, Q.copy()))
            if stand:
                if geloest is None:
                    geloest = t + 1
                    upd_bei = dict(upd)
                if treffer is not None and geloest_nach is None:
                    geloest_nach = t + 1
                    fertig = True
                    t += 1
                    break
            elif n_bekannt == S * A:
                fertig = True          # alles bekannt und eingefroren: die Politik ändert sich nie mehr
                t += 1
                break
            s = s2
            t += 1
    return {"geloest": geloest, "treffer": treffer, "geloest_nach": geloest_nach, "schritte": t,
            "plaene": plan, "updates": upd_bei if geloest is not None else dict(upd), "updates_ende": dict(upd)}


class Gammas:
    """Gamma-Zufallszahlen (Marsaglia-Tsang, in Logarithmen) aus SplitMix64 mit eigenem Zähler."""

    def __init__(self, seed, lauf=0):
        self.seed, self.lauf, self.c = seed, lauf, 0

    def u(self, n):
        if self.c + n >= (1 << 32):
            raise OverflowError("Zähler voll")
        x = uniform(self.seed, STROM_PSRL, self.lauf, np.arange(self.c, self.c + n, dtype=np.uint64))
        self.c += n
        return x

    def log_gamma(self, a):
        a = np.asarray(a, dtype=float).ravel()
        klein = a < 1.0
        d = np.where(klein, a + 1.0, a) - 1.0 / 3.0
        c = 1.0 / np.sqrt(9.0 * d)
        out = np.empty(a.size)
        offen = np.arange(a.size)
        while offen.size:
            k = offen.size
            u = self.u(3 * k)
            x = np.sqrt(-2.0 * np.log1p(-u[:k])) * np.cos(2.0 * np.pi * u[k:2 * k])
            v = (1.0 + c[offen] * x) ** 3
            pos = v > 0
            lv = np.log(np.where(pos, v, 1.0))
            dd = d[offen]
            ok = pos & (np.log1p(-u[2 * k:]) < 0.5 * x * x + dd - dd * v + dd * lv)
            out[offen[ok]] = np.log(dd[ok]) + lv[ok]
            offen = offen[~ok]
        if klein.any():
            out[klein] += np.log1p(-self.u(int(klein.sum()))) / a[klein]
        return out

    def dirichlet(self, a):
        """a: Feld (..., S); je letzter Achse eine Dirichlet-Ziehung."""
        lg = self.log_gamma(a).reshape(a.shape)
        lg -= lg.max(axis=-1, keepdims=True)
        P = np.exp(lg)
        P /= P.sum(axis=-1, keepdims=True)
        return P

    def beta(self, a, b):
        x = self.log_gamma(a)
        y = self.log_gamma(b)
        return (1.0 / (1.0 + np.exp(np.clip(y - x, -700, 700)))).reshape(a.shape)


def psrl_lauf(w, seed, budget, at, ra, rb, regel="tsde", mittel=False, quelle=None):
    """Posterior-Sampling: Dirichlet(at je Nachfolger) für die Übergänge, Beta(ra, rb) für die Belohnung.
    regel 'tsde': neue Ziehung, wenn ein Besuchszähler sich mehr als verdoppelt hat oder die Phase länger ist als die vorige;
    'fest100': alle 100 Schritte. Ausgewertet wird die gezogene (gespielte) Politik; mittel=True zusätzlich die Politik des Posterior-Mittelmodells."""
    S, A, p = w.S, w.A, w.p
    nxt, rew, alt, flk, korrekt = w.nxt, w.rew, w.alt, w.flacker, w.korrekt
    quelle = quelle or _standard_quelle(seed)
    g = Gammas(seed)
    n = np.zeros((S, A, S))
    Nsa = [[0] * A for _ in range(S)]
    Nk = [[0] * A for _ in range(S)]
    rs = np.zeros((S, A))
    N_np = np.zeros((S, A))
    ziel_wert = SCHWELLE * w.vstern()
    geloest = treffer = geloest_nach = None
    geloest_mittel = geloest_mittel_nach = None
    pol = None
    pol_m = None
    s = w.start
    t = 0
    t_k, T_vor = 0, 0
    neu = True
    stand = stand_m = False
    ziehungen = 0
    nflk = len(flk)
    fertig = False

    def pruefe(Q):
        masken = beste_masken(Q)
        if korrekt is not None:
            return all(int(masken[x]) == (1 << korrekt[x]) for x in range(S))
        return w.wert_maske(masken) >= ziel_wert

    while t < budget and not fertig:
        m_ = min(BLOCK, budget - t)
        u_tie = quelle(STROM_TIE, t, m_).tolist()
        u_rut = quelle(STROM_RUTSCH, t, m_).tolist() if p > 0 else None
        u_flk = quelle(STROM_FLACKER, t, m_).tolist() if nflk else None
        for i in range(m_):
            if regel == "tsde":
                if t - t_k > T_vor:
                    neu = True
            elif t - t_k >= 100:
                neu = True
            if neu:
                T_vor = t - t_k
                t_k = t
                Nk = [z[:] for z in Nsa]
                ziehungen += 1
                P = g.dirichlet(n + at)
                R = g.beta(ra + rs, rb + N_np - rs)
                _, Q, pol = politik_iteration(P, R, pol=pol)
                masken = beste_masken(Q).tolist()
                beste = [[j for j in range(A) if (mk >> j) & 1] for mk in masken]
                stand = pruefe(Q)
                if mittel:
                    Pm = n + at
                    Pm /= Pm.sum(axis=-1, keepdims=True)
                    Rm = (ra + rs) / (ra + rb + N_np)
                    _, Qm, pol_m = politik_iteration(Pm, Rm, pol=pol_m)
                    stand_m = pruefe(Qm)
                neu = False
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
            n[s, a, s2] += 1.0
            rs[s, a] += r
            N_np[s, a] += 1.0
            Nsa[s][a] += 1
            if regel == "tsde" and Nsa[s][a] > 2 * Nk[s][a]:
                neu = True
            if stand_m:
                if geloest_mittel is None:
                    geloest_mittel = t + 1
                if treffer is not None and geloest_mittel_nach is None:
                    geloest_mittel_nach = t + 1
            if stand:
                if geloest is None:
                    geloest = t + 1
                if treffer is not None and geloest_nach is None:
                    geloest_nach = t + 1
            if geloest_nach is not None and (not mittel or geloest_mittel_nach is not None):
                fertig = True
                t += 1
                break
            s = s2
            t += 1
    return {"geloest": geloest, "treffer": treffer, "geloest_nach": geloest_nach, "schritte": t, "ziehungen": ziehungen,
            "geloest_mittel": geloest_mittel, "geloest_mittel_nach": geloest_mittel_nach, "updates": None}
