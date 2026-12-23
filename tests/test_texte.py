"""Was man liest (App, README, Modultexte): keine internen Wörter, keine absoluten Pfade, Reihenlinks, gemeinsamer Kern unverändert."""

import hashlib
import re
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import vbe_constants as C

ROOT = Path(__file__).resolve().parent.parent
APP = str(ROOT / "app.py")
ALLE = sorted([*ROOT.glob("*.py"), *ROOT.glob("*.md"), *ROOT.glob("*.txt"), *(ROOT / "tools").glob("*.py"), *(ROOT / "daten").glob("*.json"),
               *(ROOT / "tests").glob("*.py")])
# Zerlegt geschrieben, damit diese Datei sich selbst nicht trifft.
INTERN = re.compile("Vor" "messung|PLAN" r"-\d|BAU" "-|-pla" "nung\\b|AUF" "TRAG")
PFAD = re.compile(r"[A-Za-z]:[\\/]{1,2}" "Users|/home/" r"[a-z]|/Users" "/")
SIBLINGS = ("wuerfeln-reicht-nicht-demo", "zaehler-oder-optimismus-demo", "rmax-demo", "neugier-flackerlicht-demo", "erkunden-verfahrenswahl-demo")

# SHA-256 der gemeinsamen Dateien der Reihe (Zeilenenden auf LF gebracht)
KERN = {
    "rw_rng.py": "12aabc8f8334f6e1f9915df2242943aab808ded385e3e295c77371dbb744f6cd",
    "ek_welt.py": "49605cbdc2798d80fc677ff8af6987db24bc76bb75b80688716826580281b1b8",
    "ek_lerner.py": "11a615a5b240ac69a67024887111257b589b541df0d450dff12109b5f45c1f2f",
    "ek_mess.py": "beba87e4017cc1de569ca88df3e8d9c01f27e8b862d2b7e84e41a639fcb60582",
    "ek_bonus.py": "2ec8b644cb07a779752e864c70af27bec8c71f37a743d18b985eb671693ef0cc",
    "ek_mbie.py": "23e377f48f4d7d977cdf173e32ca1728d95a3f91a635aa25a2b3d7eb3838ea57",
    "ek_raster.py": "614499ff9d9a334829076bab705919932dbd22a0db39d53d6258178ee784d5eb",
}
# Die gemeinsamen Dateien der Reihe bleiben byte-gleich (siehe unten); ihre Modultexte werden hier nicht geprüft.
DATEIEN = [p for p in ALLE if p.name not in KERN]


@pytest.mark.parametrize("datei", DATEIEN, ids=lambda p: p.name)
def test_keine_internen_woerter_und_keine_absoluten_pfade(datei):
    text = datei.read_text(encoding="utf-8")
    assert not INTERN.search(text), INTERN.search(text).group()
    assert not PFAD.search(text), PFAD.search(text).group()


@pytest.mark.parametrize("name", list(KERN))
def test_gemeinsame_dateien_unveraendert(name):
    inhalt = (ROOT / name).read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.sha256(inhalt).hexdigest() == KERN[name]


def test_kein_fester_port():
    assert "port" not in (ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8")


def _alle_texte(at):
    teile = []
    for art in ("markdown", "caption", "info", "warning", "success", "subheader", "title"):
        teile += [e.value for e in getattr(at, art)]
    teile += [e.label for e in at.expander] + [t.label for t in at.tabs] + [m.label + " " + (m.help or "") for m in at.metric]
    teile += [b.label + " " + (b.help or "") for b in at.button]
    return "\n".join(teile)


@pytest.mark.parametrize("query", [{}, {"welt": "gang12", "karte": "lager2p", "mu": "0.99"}, {"karte": "gang12p", "kappa": "1", "laufmu": "0.00001"}])
def test_texte_der_app(query):
    at = AppTest.from_file(APP, default_timeout=300)
    for k, v in query.items():
        at.query_params[k] = v
    at.run()
    assert not at.exception
    text = _alle_texte(at)
    for wort in ("Stück", "Preset", "Seed " "und", "nan", "None", "inf"):
        assert not re.search(rf"\b{wort}\b", text), wort


def test_readme_nennt_die_reihe_die_geschwister_und_sich_selbst():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "Teil der Reihe „Erkunden bei seltener Belohnung“" in text
    for repo in (*SIBLINGS, "vorwissen-beim-erkunden-demo"):
        assert f"https://github.com/sebastianhanisch-net/{repo}" in text
    assert "https://sebastianhanisch-vorwissen-beim-erkunden-demo.streamlit.app/" in text
    assert "Zufalls-Seed" in text and C.ROH_DATEI in text
