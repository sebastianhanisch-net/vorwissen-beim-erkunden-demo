"""Zweite Rechenwege: Ziehungen gegen geschlossene Formeln und gegen numpy, Politikiteration gegen Wertiteration, „gelöst“ durch iterative
Bewertung nachgerechnet, und ein eigener, kleiner Posterior-Sampling-Lerner gegen den Kern."""

import math

import numpy as np
import pytest

import vbe_evaluation as E
from ek_lerner import Gammas
from ek_mess import lauf
from ek_welt import GAMMA, beste_masken, gang, lager, politik_iteration


@pytest.mark.parametrize("a", [0.05, 0.5, 1.0, 4.5])
def test_gamma_mittel_und_varianz(a):
    n = 200_000
    x = np.exp(Gammas(3001).log_gamma(np.full(n, a)))
    assert abs(x.mean() - a) < 5 * math.sqrt(a / n)
    assert x.var() == pytest.approx(a, rel=0.06 if a < 0.1 else 0.03)


@pytest.mark.parametrize("alpha", [(1.5, 0.5, 0.5), (0.02, 0.02, 1.02, 0.02)])
def test_dirichlet_mittel_und_varianz(alpha):
    n = 100_000
    al = np.array(alpha)
    s = al.sum()
    x = Gammas(3002).dirichlet(np.tile(al, (n, 1)))
    assert np.allclose(x.sum(axis=1), 1.0)
    var = al * (s - al) / (s * s * (s + 1))
    assert np.all(np.abs(x.mean(axis=0) - al / s) < 5 * np.sqrt(var / n))
    assert x.var(axis=0) == pytest.approx(var, rel=0.06)


@pytest.mark.parametrize("a,b", [(0.001, 0.999), (0.5, 0.5), (1.0, 1.0), (3.0, 2.0)])
def test_beta_mittel_und_varianz(a, b):
    n = 200_000
    x = Gammas(3003).beta(np.full(n, a), np.full(n, b))
    mittel, var = a / (a + b), a * b / ((a + b) ** 2 * (a + b + 1))
    assert np.all((x >= 0) & (x <= 1))
    assert abs(x.mean() - mittel) < 5 * math.sqrt(var / n)
    assert x.var() == pytest.approx(var, rel=0.08 if a < 0.01 else 0.03)


def _anteil_richtig(ziehe, w, n):
    """Anteil der Ziehungen aus dem leeren Posterior, deren beste Strategie in jedem Feld genau die richtige Aktion ist."""
    richtig = 0
    soll = [1 << k for k in w.korrekt]
    for _ in range(n):
        p, r = ziehe()
        _, q, _ = politik_iteration(p, r)
        richtig += beste_masken(q).tolist() == soll
    return richtig / n


@pytest.mark.parametrize("laenge", [2, 3])
def test_anteil_richtiger_ziehungen_wie_mit_numpy(laenge):
    w = gang(laenge, 0.0, 3000)
    s, a, n = w.S, w.A, 2000
    kappa, mu = 0.2, 0.5
    g = Gammas(3004)
    eigen = _anteil_richtig(lambda: (g.dirichlet(np.full((s, a, s), kappa)), g.beta(np.full((s, a), mu), np.full((s, a), 1 - mu))), w, n)
    rng = np.random.default_rng(7)
    ref = _anteil_richtig(lambda: (rng.dirichlet(np.full(s, kappa), size=(s, a)), rng.beta(mu, 1 - mu, size=(s, a))), w, n)
    se = math.sqrt(ref * (1 - ref) / n + eigen * (1 - eigen) / n)
    assert 0.02 < eigen < 0.6
    assert abs(eigen - ref) < 4 * se


def _wertiteration(p, r, genau=1e-10):
    v = np.zeros(len(r))
    while True:
        neu = (r + GAMMA * p @ v).max(axis=1)
        if np.abs(neu - v).max() < genau:
            return neu
        v = neu


def test_politikiteration_auf_gezogenen_modellen_wie_wertiteration():
    g = Gammas(3005)
    for s, a in ((4, 2), (8, 4), (12, 2)):
        for _ in range(5):
            p = g.dirichlet(np.full((s, a, s), 0.3))
            r = g.beta(np.full((s, a), 0.5), np.full((s, a), 0.5))
            v, _, _ = politik_iteration(p, r)
            assert v == pytest.approx(_wertiteration(p, r), abs=1e-6)


def test_gelistet_heisst_wirklich_95_prozent():
    """`wert_maske` (lineares Gleichungssystem) gegen iterative Bewertung derselben Strategie mit eigenem Übergangsmodell."""
    w = lager(2, 3000, p=0.1)
    s_n, a_n = w.S, w.A
    p = np.zeros((s_n, a_n, s_n))
    r = np.zeros((s_n, a_n))
    for s in range(s_n):
        for a in range(a_n):
            for e, gewicht in [(a, 0.9), (w.alt[a][0], 0.05), (w.alt[a][1], 0.05)]:
                p[s, a, w.nxt[s][e]] += gewicht
                r[s, a] += gewicht * w.rew[s][e]
    vstern = _wertiteration(p, r)[w.start]
    assert vstern == pytest.approx(w.vstern(), abs=1e-6)
    rng = np.random.default_rng(3)
    for _ in range(10):
        masken = rng.integers(1, 16, size=s_n)
        pi = ((masken[:, None] >> np.arange(a_n)) & 1).astype(float)
        pi /= pi.sum(axis=1, keepdims=True)
        ppi, rpi = np.einsum("sa,sat->st", pi, p), (pi * r).sum(axis=1)
        v = np.zeros(s_n)
        for _ in range(4000):
            v = rpi + GAMMA * ppi @ v
        assert w.wert_maske(masken) == pytest.approx(v[w.start], abs=1e-6)


def _eigene_politikiteration(p, r, pi):
    """Eigene Politikiteration (lineares Gleichungssystem), beginnt bei der Strategie `pi` (Index je Feld)."""
    n = len(r)
    for _ in range(100):
        v = np.linalg.solve(np.eye(n) - GAMMA * p[np.arange(n), pi], r[np.arange(n), pi])
        q = r + GAMMA * p @ v
        neu = np.where(q.max(axis=1) > q[np.arange(n), pi] + 1e-10, q.argmax(axis=1), pi)
        if np.array_equal(neu, pi):
            break
        pi = neu
    return q, pi


def _wahrer_wert(w, beste):
    """Wert im wahren Gang (ohne Rutschen) am Start, Gleichstände gleichverteilt."""
    n = w.S
    p = np.zeros((n, n))
    r = np.zeros(n)
    for s in range(n):
        for a in beste[s]:
            p[s, w.nxt[s][a]] += 1 / len(beste[s])
            r[s] += w.rew[s][a] / len(beste[s])
    return np.linalg.solve(np.eye(n) - GAMMA * p, r)[w.start]


def _eigener_psrl(laenge, seed, kappa, mu, budget=5000):
    """Kleiner, eigenständiger Posterior-Sampling-Lerner für den Gang (numpy-Zufall, eigene Politikiteration, Verdopplungsregel)."""
    rng = np.random.default_rng(seed)
    w = gang(laenge, 0.0, seed)
    s_n = w.S
    vstern = _wahrer_wert(w, [[k] for k in w.korrekt])
    pi = np.zeros(s_n, int)
    zahl = np.zeros((s_n, 2, s_n))
    beloh = np.zeros((s_n, 2))
    stand = np.zeros((s_n, 2))
    besuche = np.zeros((s_n, 2))
    s, treffer, seit, vorige = 0, None, 0, 0
    neu = True
    for t in range(budget):
        if neu or seit > vorige:
            vorige, seit, neu = seit, 0, False
            stand = besuche.copy()
            # Gamma(a) = Gamma(a + 1) * U^(1/a), im Logarithmus: bei kleinem a liefe die direkte Ziehung auf lauter Nullen
            form = zahl + kappa
            lg = np.log(rng.gamma(form + 1.0)) + np.log1p(-rng.random(form.shape)) / form
            p = np.exp(lg - lg.max(axis=2, keepdims=True))
            p /= p.sum(axis=2, keepdims=True)
            r = rng.beta(mu + beloh, 1 - mu + besuche - beloh)
            q, pi = _eigene_politikiteration(p, r, pi)
            beste = [np.flatnonzero(q[x] >= q[x].max() - 1e-9) for x in range(s_n)]
            geloest = _wahrer_wert(w, beste) >= 0.95 * vstern
        a = int(rng.choice(beste[s]))
        s2, rew = w.nxt[s][a], w.rew[s][a]
        if rew and treffer is None:
            treffer = t + 1
        zahl[s, a, s2] += 1
        beloh[s, a] += rew
        besuche[s, a] += 1
        if besuche[s, a] > 2 * stand[s, a]:
            neu = True
        if geloest and treffer is not None:
            return t + 1
        s = s2
        seit += 1
    return None


def test_eigener_lerner_und_kern_liegen_beieinander():
    seeds = range(3000, 3040)
    eigen = [_eigener_psrl(5, s, 1e-3, 0.5) for s in seeds]
    kern = [lauf("psrl", E.psrl_cfg(1e-3, 0.5), ("gang", 5, 0.0), s, 5000)["geloest_nach"] for s in seeds]
    assert all(x is not None for x in eigen + kern)
    assert 0.7 < float(np.median(kern)) / float(np.median(eigen)) < 1.45
