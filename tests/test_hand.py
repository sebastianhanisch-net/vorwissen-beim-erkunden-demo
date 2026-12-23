"""Von Hand nachgerechnete Zahlen zum Vorwissen (exakte Brüche) und eine Mini-Instanz gegen den Kern.

Gang mit zwei Feldern, Aktion 0 ist in beiden Feldern richtig. Gesehen: (Feld 0, Aktion 0) -> Feld 1 und (Feld 0, Aktion 1) -> Feld 0, je einmal
ohne Belohnung; Feld 1 nie probiert. Vorwissen κ = 1/2 (= 1/S), μ = 1/2, n0 = 1."""

from fractions import Fraction as F

import numpy as np
import pytest

import vbe_evaluation as E
from ek_lerner import Gammas
from ek_mess import lauf


def glaube(kappa, s, n=1):
    """Posterior-Mittel des einen gesehenen Nachfolgers nach n gleichen Beobachtungen bei s Zuständen."""
    return (n + kappa) / (n + s * kappa)


@pytest.mark.parametrize("kappa,s,wert", [(F(1, 2), 2, F(3, 4)), (F(1, 1000), 2, F(1001, 1002)), (F(1, 50), 50, F(51, 100)),
                                          (F(1, 1000), 50, F(1001, 1050)), (F(1), 50, F(2, 51))])
def test_glaube_an_den_gesehenen_nachfolger(kappa, s, wert):
    assert glaube(kappa, s) == wert


def test_glaube_an_die_belohnung_nach_nullen():
    # a = μ n0, b = (1 - μ) n0; Mittel nach k Nullen: a / (a + b + k)
    a = b = F(1, 2)
    assert a / (a + b + 1) == F(1, 4) and a / (a + b + 4) == F(1, 10)
    a2 = b2 = F(1, 100)
    assert a2 / (a2 + b2 + 1) == F(1, 102)


def test_die_ziehungen_treffen_im_mittel_die_bruchzahlen():
    # Dirichlet(1 + κ, κ) mit κ = 1/2: Mittel (3/4, 1/4); Beta(1/2, 3/2): Mittel 1/4
    g = Gammas(3000)
    n = 200_000
    d = g.dirichlet(np.tile(np.array([1.5, 0.5]), (n, 1)))
    assert abs(d[:, 0].mean() - 0.75) < 0.005
    b = g.beta(np.full(n, 0.5), np.full(n, 1.5))
    assert abs(b.mean() - 0.25) < 0.005


def test_wert_im_mittelmodell_von_hand():
    """γ = 1/2 (nur hier, damit die Zahlen klein bleiben): V = (2/3, 8/9), Q(Feld 0, ·) = (2/3, 11/18)."""
    g = F(1, 2)
    p01, p00 = F(3, 4), F(3, 4)          # (0, a0) -> 1 und (0, a1) -> 0 mit 3/4
    r0, r1 = F(1, 4), F(1, 2)            # einmal gesehen bzw. nie gesehen
    c0, c1 = r1 / (1 - g / 2), (g / 2) / (1 - g / 2)      # V1 = c0 + c1 V0
    v0 = (r0 + g * p01 * c0) / (1 - g * p01 * c1 - g * (1 - p01))
    v1 = c0 + c1 * v0
    assert (v0, v1) == (F(2, 3), F(8, 9))
    assert r0 + g * (p01 * v1 + (1 - p01) * v0) == F(2, 3)
    assert r0 + g * ((1 - p00) * v1 + p00 * v0) == F(11, 18)
    # Gegenprobe mit Wertiteration auf demselben Modell
    p = np.zeros((2, 2, 2))
    p[0, 0], p[0, 1], p[1, :] = [0.25, 0.75], [0.75, 0.25], [0.5, 0.5]
    r = np.array([[0.25, 0.25], [0.5, 0.5]])
    v = np.zeros(2)
    for _ in range(200):
        v = (r + 0.5 * p @ v).max(axis=1)
    assert v == pytest.approx([2 / 3, 8 / 9], abs=1e-12)


def test_psrl_loest_den_kuerzesten_gang():
    erg = lauf("psrl", E.psrl_cfg(1e-3, 0.5), ("gang", 2, 0.0), 3000, 1000)
    assert erg["geloest_nach"] is not None and erg["treffer"] >= 2 and erg["geloest_nach"] >= erg["treffer"]


def test_konfiguration_aus_kappa_und_mu():
    assert E.psrl_cfg(1e-4, 1e-3) == dict(at=1e-4, ra=0.001, rb=0.999, regel="tsde")
    assert E.psrl_cfg(0.5, 0.25, n0=20.0) == dict(at=0.5, ra=5.0, rb=15.0, regel="tsde")
