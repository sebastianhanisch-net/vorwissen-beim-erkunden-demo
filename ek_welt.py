"""Umwelten der Reihe "Erkunden": Gang mit Rückfall und Lager mit Räumen, dazu die exakten Löser (Orakel).

Beide Umwelten sind fortlaufende MDPs (keine Episodengrenze): nach der Belohnung geht es am Start weiter. gamma = 0,99.
Zähleinheit: Schritte in der Umgebung."""

import numpy as np

from rw_rng import ganzzahl

GAMMA = 0.99
SCHWELLE = 0.95

STROM_WELT = 40      # richtige Aktion je Feld, Türen, Schlüssel, Flackerfeld
STROM_EPS = 41       # ε-Münze
STROM_ZUFALL = 42    # ε-Zufallsaktion
STROM_TIE = 43       # Gleichstand
STROM_RUTSCH = 44    # Rutschen
STROM_FLACKER = 45   # Anzeigewert am Flackerfeld
STROM_PSRL = 46      # Posterior-Sampling


class Welt:
    """nxt[s][a] = Nachfolger der AUSGEFÜHRTEN Aktion (-1 = Flackerwurf), rew[s][a] = Belohnung der ausgeführten Aktion.
    Mit Wahrscheinlichkeit p wird statt a eine Aktion aus alt[a] ausgeführt (gleichverteilt)."""

    def __init__(self, nxt, rew, start, p=0.0, alt=None, flacker=None, ist_flacker=None, korrekt=None, name=""):
        self.nxt, self.rew, self.start, self.p, self.alt = nxt, rew, start, p, alt
        self.S, self.A = len(nxt), len(nxt[0])
        self.flacker = flacker or []
        self.ist_flacker = ist_flacker or [False] * self.S
        self.korrekt = korrekt          # nur Gang
        self.name = name
        self._PR = None
        self._vstern = None

    def PR(self):
        """Exaktes Modell: P[s,a,s'] und R[s,a] (mit Rutschen und Flackerwurf)."""
        if self._PR is None:
            S, A, p = self.S, self.A, self.p
            P = np.zeros((S, A, S))
            R = np.zeros((S, A))
            for s in range(S):
                for a in range(A):
                    teile = [(a, 1.0 - p)]
                    if p > 0:
                        teile += [(e, p / len(self.alt[a])) for e in self.alt[a]]
                    for e, w in teile:
                        s2 = self.nxt[s][e]
                        if s2 < 0:
                            for f in self.flacker:
                                P[s, a, f] += w / len(self.flacker)
                        else:
                            P[s, a, s2] += w
                        R[s, a] += w * self.rew[s][e]
            self._PR = (P, R)
        return self._PR

    def wert_politik(self, pi):
        """V^pi exakt (lineares Gleichungssystem); pi[s,a] Wahrscheinlichkeiten."""
        P, R = self.PR()
        Ppi = np.einsum("sa,sat->st", pi, P)
        Rpi = (pi * R).sum(axis=1)
        return np.linalg.solve(np.eye(self.S) - GAMMA * Ppi, Rpi)

    def wert_maske(self, masken):
        """Wert am Start der gierigen Politik mit zufälligem Gleichstand: masken[s] = Bitmaske der besten Aktionen."""
        m = np.asarray(masken, dtype=np.int64)
        bits = ((m[:, None] >> np.arange(self.A)) & 1).astype(float)
        pi = bits / bits.sum(axis=1, keepdims=True)
        return float(self.wert_politik(pi)[self.start])

    def vstern(self):
        if self._vstern is None:
            P, R = self.PR()
            V, _, _ = politik_iteration(P, R)
            self._vstern = float(V[self.start])
        return self._vstern


def politik_iteration(P, R, unbekannt=None, vmax=0.0, pol=None):
    """Exakte Politikiteration (stetig, diskontiert). Unbekannte Paare (R-Max) haben festen Wert vmax.
    Gibt V, Q und die Politik zurück."""
    S, A = R.shape
    if pol is None:
        pol = np.zeros(S, dtype=np.int64)
    idx = np.arange(S)
    for _ in range(1000):
        Pp = P[idx, pol]
        Rp = R[idx, pol].copy()
        M = -GAMMA * Pp
        if unbekannt is not None:
            u = unbekannt[idx, pol]
            M[u] = 0.0
            Rp[u] = vmax
        M[idx, idx] += 1.0
        V = np.linalg.solve(M, Rp)
        Q = R + GAMMA * (P @ V)
        if unbekannt is not None:
            Q[unbekannt] = vmax
        neu = Q.argmax(axis=1)
        besser = Q[idx, neu] > Q[idx, pol] + 1e-9
        if not besser.any():
            return V, Q, pol
        pol = np.where(besser, neu, pol)
    raise RuntimeError("Politikiteration konvergiert nicht")


def beste_masken(Q):
    m = Q.max(axis=1, keepdims=True)
    return ((Q >= m - 1e-9) << np.arange(Q.shape[1])).sum(axis=1)


def gang(L, p, seed):
    """Gang mit Rückfall: L Felder, 2 Aktionen, je Feld (je Seed) eine richtig; falsch -> Start; Belohnung 1 nach L richtigen."""
    c = [int(x) for x in ganzzahl(seed, STROM_WELT, 0, np.arange(L), 2)]
    nxt = [[0, 0] for _ in range(L)]
    rew = [[0.0, 0.0] for _ in range(L)]
    for s in range(L):
        if s == L - 1:
            rew[s][c[s]] = 1.0
        else:
            nxt[s][c[s]] = s + 1
    return Welt(nxt, rew, 0, p=p, alt=[[1], [0]], korrekt=c, name=f"gang L={L} p={p}")


ZUEGE = ((0, -1), (0, 1), (-1, 0), (1, 0))     # oben, unten, links, rechts
ALT4 = [[2, 3], [2, 3], [0, 1], [0, 1]]        # Rutschen: eine der beiden senkrechten Richtungen


def lager(k, seed, p=0.0, schluessel=False, flackern=False, raum=5, werte=50):
    """k Räume raum x raum in Reihe, je eine Tür (Zeile je Seed), Start links unten in Raum 1, Ziel rechts oben im letzten Raum.
    schluessel: die letzte Tür ist verschlossen, der Schlüssel liegt (je Seed) in Raum 1; Zustand = (Feld, Schlüssel).
    flackern: auf einem Feld der oberen Zeile von Raum 1 zeigt 'oben' (Wandstoß) zufällig einen von `werte` Werten,
    der Teil des Zustands ist; jede andere Aktion löscht die Anzeige."""
    B, H = k * raum + (k - 1), raum
    tuer_y = [int(x) for x in ganzzahl(seed, STROM_WELT, 1, np.arange(max(k - 1, 1)), raum)]
    wand = {raum + i * (raum + 1): tuer_y[i] for i in range(k - 1)}
    start, ziel = (0, raum - 1), (B - 1, 0)
    frei = [(x, y) for x in range(B) for y in range(H) if (x not in wand or wand[x] == y) and (x, y) != ziel]
    taste = None
    if schluessel:
        kand = [(x, y) for x in range(raum) for y in range(H) if (x, y) != start]
        taste = kand[int(ganzzahl(seed, STROM_WELT, 2, 0, len(kand)))]
    letzte_wand = max(wand) if wand else None
    nk = 2 if schluessel else 1
    nr = {}
    for kk in range(nk):
        for z in frei:
            nr[(z, kk)] = len(nr)
    S0 = len(nr)
    nxt = [[0] * 4 for _ in range(S0)]
    rew = [[0.0] * 4 for _ in range(S0)]
    start_nr = nr[(start, 0)]
    for (z, kk), s in nr.items():
        for a, (dx, dy) in enumerate(ZUEGE):
            zz = (z[0] + dx, z[1] + dy)
            if zz == ziel:
                nxt[s][a], rew[s][a] = start_nr, 1.0
                continue
            if not (0 <= zz[0] < B and 0 <= zz[1] < H) or (zz[0] in wand and wand[zz[0]] != zz[1]):
                zz = z
            if schluessel and zz[0] == letzte_wand and kk == 0:
                zz = z
            k2 = 1 if (schluessel and zz == taste) else kk
            nxt[s][a] = nr[(zz, k2)]
    flk, ist = [], [False] * S0
    if flackern:
        fx = int(ganzzahl(seed, STROM_WELT, 3, 0, raum))
        f0 = nr[((fx, 0), 0)]
        basis = list(nxt[f0])
        basis_r = list(rew[f0])
        nxt[f0][0] = -1
        ist[f0] = True
        for _ in range(werte):
            flk.append(len(nxt))
            zeile = list(basis)
            zeile[0] = -1
            nxt.append(zeile)
            rew.append(list(basis_r))
            ist.append(True)
    return Welt(nxt, rew, start_nr, p=p, alt=ALT4, flacker=flk, ist_flacker=ist,
                name=f"lager k={k} p={p} schluessel={int(schluessel)} flackern={int(flackern)}")


def kuerzester_weg(w):
    """Schritte vom Start bis zur Belohnung (Breitensuche, deterministische Aktionen ohne Rutschen)."""
    rand, gesehen, d = [w.start], {w.start}, 0
    while rand:
        d += 1
        neu = []
        for s in rand:
            for a in range(w.A):
                if w.rew[s][a] > 0:
                    return d
                s2 = w.nxt[s][a]
                if s2 >= 0 and s2 not in gesehen:
                    gesehen.add(s2)
                    neu.append(s2)
        rand = neu
    return None
