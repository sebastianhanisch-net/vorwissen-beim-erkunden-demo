"""Eigenschaften des Verfahrens und des Live-Laufs."""

import numpy as np
import pytest

import vbe_constants as C
import vbe_evaluation as E
from ek_lerner import Gammas, psrl_lauf
from ek_mess import lauf
from ek_welt import lager
from vbe_lauf import BREITE, HOEHE, felder, lauf_mit_besuchen


def _kern(kappa, mu, seed, budget):
    w = lager(2, seed)
    cfg = E.psrl_cfg(kappa, mu)
    if cfg["at"] == "1/S":
        cfg["at"] = 1.0 / w.S
    return psrl_lauf(w, seed, budget, **cfg)


@pytest.mark.slow
@pytest.mark.parametrize("kappa,mu,seed", [(1e-3, 3e-3, 3001), ("1/S", 0.1, 3002)])
def test_der_live_lauf_ist_der_lauf_des_kerns(kappa, mu, seed):
    live = lauf_mit_besuchen(kappa, mu, seed, 5_000)
    assert live["erg"] == _kern(kappa, mu, seed, 5_000)
    assert sum(live["vor"]) + sum(live["nach"]) == live["erg"]["schritte"]
    if live["erg"]["treffer"] is not None:
        assert sum(live["vor"]) == live["erg"]["treffer"]


def test_gleiche_eingaben_gleiche_laeufe():
    a = lauf("psrl", E.psrl_cfg(1e-3, 0.5), ("gang", 8, 0.1), 3005, 5000)
    assert a == lauf("psrl", E.psrl_cfg(1e-3, 0.5), ("gang", 8, 0.1), 3005, 5000)


@pytest.mark.parametrize("seed", [3000, 3007, 3011])
@pytest.mark.parametrize("p", [0.0, 0.1])
def test_geloest_nach_liegt_nie_vor_der_ersten_belohnung(seed, p):
    r = lauf("psrl", E.psrl_cfg(1e-3, 0.9), ("gang", 8, p), seed, 20_000)
    assert r["geloest_nach"] >= r["treffer"] and r["geloest"] <= r["geloest_nach"]


@pytest.mark.slow
def test_jedes_erstmals_probierte_paar_loest_eine_ziehung_aus():
    """Zieht neu, sobald ein Besuchszähler sich mehr als verdoppelt hat; 0 -> 1 zählt. Also: je erstmals probiertem Paar eine Ziehung."""
    w = lager(2, 3000)
    w.vstern()
    schritte = []

    class Zeile(list):
        def __init__(self, werte, s):
            super().__init__(werte)
            self.s = s

        def __getitem__(self, i):
            schritte.append((self.s, i))
            return list.__getitem__(self, i)

    w.nxt = [Zeile(z, s) for s, z in enumerate(w.nxt)]
    erg = psrl_lauf(w, 3000, 1000, at=1e-3, ra=0.5, rb=0.5)
    assert erg["ziehungen"] >= 1 + len(set(schritte[:-1]))


def test_bei_kleinem_kappa_sind_bei_besuchten_paaren_nur_gesehene_nachfolger_moeglich():
    n = np.zeros((6, 2, 6))
    n[0, 0, 1] = 3
    n[0, 1, 0] = 1
    n[1, 0, 2] = 2
    p = Gammas(3008).dirichlet(n + 1e-12)
    assert p[0, 0, 1] > 1 - 1e-8 and p[0, 1, 0] > 1 - 1e-8 and p[1, 0, 2] > 1 - 1e-8
    assert np.allclose(p.sum(axis=2), 1.0)


def test_eine_ziehung_braucht_s_a_s_und_zweimal_s_a_gammazahlen(monkeypatch):
    """Jedes Feld ist möglicher Nachfolger (S je Paar); dazu je Paar zwei Gammazahlen für die Belohnung."""
    groessen = []
    echt = Gammas.log_gamma

    def zaehlen(self, a):
        groessen.append(np.asarray(a).size)
        return echt(self, a)

    monkeypatch.setattr(Gammas, "log_gamma", zaehlen)
    w = lager(2, 3000)
    erg = psrl_lauf(w, 3000, 1, at=1e-3, ra=0.5, rb=0.5)
    assert erg["ziehungen"] == 1 and groessen == [w.S * w.A * w.S, w.S * w.A, w.S * w.A]


def test_bei_kleinem_kappa_zieht_ein_nie_probiertes_paar_meist_ein_einzelnes_feld():
    p = Gammas(3009).dirichlet(np.full((2000, 50), 1e-4))
    assert (p.max(axis=1) > 0.99).mean() > 0.9


def test_felder_stimmen_mit_den_nachfolgern_des_kerns_ueberein():
    for seed in (3000, 3001, 3002, 3029):
        w = lager(2, seed)
        f = felder(seed)
        nummer = {z: i for i, z in enumerate(f["feld"])}
        assert len(f["feld"]) == w.S == BREITE * HOEHE - (HOEHE - 1) - 1
        assert nummer[f["start"]] == w.start
        for (x, y), s in nummer.items():
            for a, (dx, dy) in enumerate(((0, -1), (0, 1), (-1, 0), (1, 0))):
                ziel = (x + dx, y + dy)
                if ziel == f["ziel"]:
                    assert w.rew[s][a] == 1.0 and w.nxt[s][a] == w.start
                else:
                    erwartet = nummer.get(ziel, s)           # Wand oder Rand: stehen bleiben
                    assert w.nxt[s][a] == erwartet and w.rew[s][a] == 0.0


@pytest.mark.slow
def test_der_live_lauf_am_reglermaximum_haelt_das_budget():
    erg = lauf_mit_besuchen(1.0, 0.99, 3000, 3_000)["erg"]          # die teuerste Reglerstellung, mit kleinem Budget
    assert erg["schritte"] <= 3_000 and erg["ziehungen"] > 1
