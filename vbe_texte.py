"""Die Texte der App. Zahlen kommen aus den vorgerechneten Zellen, nichts wird von Hand abgeschrieben."""

import json

import vbe_constants as C
import vbe_evaluation as E
from ek_raster import FEST

INTRO = (
    "Ein Roboter sucht in einem kleinen Lager das Ziel. Nur dort gibt es eine Belohnung, und er weiß nicht, wo es liegt. "
    "Er nutzt **Posterior-Sampling**: Er zieht sich aus allem, was er gesehen hat, **eine mögliche Welt** und handelt so, als wäre sie die echte. "
    "Was er **vorher** für möglich hält, sein **Vorwissen**, lenkt, wie er sucht. Weiter unten stehen der **Fachteil**, die **Grenzen** und die "
    "**Formeln**."
)

ABLAUF = """
1. Die Welt kennt er nicht: nicht die Wirkung der Aktionen und nicht, wo es eine Belohnung gibt. Er weiß nur, in welchem Feld er steht.
2. Er zieht sich ein **ganzes Modell** der Welt: je Feld und Aktion eine Chance für jedes Feld als Nachfolger (welche Felder benachbart sind, weiß
   er nicht) und eine für die Belohnung. Für dieses Modell rechnet er die beste Strategie aus und folgt ihr.
3. Ein neues Modell zieht er, sobald er etwas deutlich öfter probiert hat als beim letzten Mal (ein Besuchszähler hat sich mehr als verdoppelt,
   auch von 0 auf 1) oder die Phase länger wird als die vorige.
4. Zwei Stellschrauben bestimmen das Vorwissen: **μ** ist die Belohnung, die er von einer nie probierten Aktion erwartet. **κ** sagt, wie sehr er
   mit Ausgängen rechnet, die er nie gesehen hat.
5. **Gelöst** ist die Aufgabe, wenn die Strategie des gezogenen Modells gut genug ist **und** er die Belohnung schon einmal gesehen hat. Gut genug
   heißt im Lager: in der echten Welt mindestens 95 % des besten Werts; im Gang: auf jedem Feld genau die richtige Aktion. Gezählt werden Schritte in der Welt.
"""

_WELT_TABELLE = ("gang12", "gang12p", "lager2", "lager2p", "lager2s")


def zelle_text(z):
    """Median, dahinter in Klammern die Zahl der Läufe ohne Lösung (nur wenn es welche gibt)."""
    text = E.schritte(z["median"])
    return f"{text} ({z['nie']} ohne)" if z["nie"] else text


def psrl_abgestimmt(zell, wahl, aufgabe):
    cfg = wahl[aufgabe]["psrl"]["cfg"]
    if aufgabe == "lager2s":
        return E.finde(zell, "vergleich", aufgabe, "psrl", cfg)
    return E.finde(zell, "raster", aufgabe, "psrl", cfg)


def cfg_text(cfg):
    return f"κ = {E.kappa_text(cfg['at'])}, μ = {E.mu_text(cfg['ra'])}"


def spanne_tabelle(zell):
    """Je Welt über alle 77 Zellen: beste und schlechteste Zelle, Zellen unter dem 1,5-Fachen von R-Max, Zellen mit Läufen ohne Lösung."""
    kopf = ("| Welt | beste Zelle | schlechteste Zelle | Zellen unter 1,5 × R-Max | Zellen mit Läufen ohne Lösung |\n"
            "|---|---|---|---|---|\n")
    zeilen = []
    for w in C.WELTEN:
        m = {(k, mu): E.raster_zelle(zell, w, k, mu) for k in C.KAPPA for mu in C.MU}
        k = E.zaehle_karte(m, E.vergleich(zell, w, "rmax")["median"])
        (bk, bm), (sk, sm) = k["beste"], k["schlechteste"]
        zeilen.append(f"| {C.WELT_NAMEN[w]} | {E.schritte(k['median_beste'])} (κ = {E.kappa_text(bk)}, μ = {E.mu_text(bm)}) | "
                      f"{E.schritte(k['median_schlechteste'])} (κ = {E.kappa_text(sk)}, μ = {E.mu_text(sm)}) | {k['unter']} von {k['n']} | "
                      f"{k['mit_ausfall']} |")
    return kopf + "\n".join(zeilen)


def vergleich_tabelle(zell, wahl):
    kopf = ("| Aufgabe | Posterior-Sampling (abgestimmt) | R-Max | MBIE-EB | Q-Learning, hoher Startwert | Q-Learning, Zufallszüge |\n"
            "|---|---|---|---|---|---|\n")
    zeilen = []
    for aufgabe in _WELT_TABELLE:
        p = psrl_abgestimmt(zell, wahl, aufgabe)
        r = E.vergleich(zell, aufgabe, "rmax")
        mb = zelle_text(E.vergleich(zell, aufgabe, "mbie")) if "mbie" in C.VERGLEICH[aufgabe] else "nicht gemessen"
        zeilen.append(f"| {C.WELT_NAMEN[aufgabe]} | {zelle_text(p)} | {zelle_text(r)} (m = {wahl[aufgabe]['rmax']['cfg']['m']}) | {mb} | "
                      f"{zelle_text(E.vergleich(zell, aufgabe, 'opt'))} | {zelle_text(E.vergleich(zell, aufgabe, 'eps'))} |")
    return kopf + "\n".join(zeilen)


def raster_satz():
    """Wie viele Einstellungen je Verfahren zur Wahl standen."""
    n = {v: len(E.raster_von(v, "lager2")) for v in ("psrl", "rmax", "mbie", "opt", "eps")}
    return (f"Die Raster sind ungleich groß: Posterior-Sampling {n['psrl']} Einstellungen (Lager mit Schlüssel {len(E.raster_von('psrl', 'lager2s'))}), "
            f"R-Max {n['rmax']}, MBIE-EB {n['mbie']}, Q-Learning {n['opt']} mit hohem Startwert und {n['eps']} mit Zufallszügen.")


def standard_faktoren(zell, wahl):
    """Wievielmal so viele Schritte wie abgestimmt der Standard (κ = 1/S, Beta(1;1)) braucht: (kleinster, größter Faktor) über die vier Welten."""
    f = [E.finde(zell, "standard", w, "psrl", E.STANDARD)["median"] / psrl_abgestimmt(zell, wahl, w)["median"] for w in C.WELTEN]
    return min(f), max(f)


def uebertrag_zellen(zell):
    """Eine früher für die Reihe festgelegte Einstellung (κ = 0,0001, μ = 0,001; nicht die hier abgestimmte) auf 2, 3 und 4 Räumen."""
    fest = dict(FEST["psrl"][1])
    return {a: E.finde(zell, "raster" if a == "lager2" else "transfer", a, "psrl", fest) for a in ("lager2", "lager3", "lager4")}


def uebertrag_tabelle(zell, wahl):
    kopf = "| Lager | Posterior-Sampling | R-Max (abgestimmt) | Q-Learning, hoher Startwert (abgestimmt) |\n|---|---|---|---|\n"
    zeilen = []
    for aufgabe, z in uebertrag_zellen(zell).items():
        zeilen.append(f"| {C.WELT_NAMEN[aufgabe]} | {zelle_text(z)} | {zelle_text(E.vergleich(zell, aufgabe, 'rmax'))} | "
                      f"{zelle_text(E.vergleich(zell, aufgabe, 'opt'))} |")
    return kopf + "\n".join(zeilen)


def median_tabelle(zell, wahl):
    """R-Max mit zwei Abstimmungen: zuerst die wenigsten Läufe ohne Lösung (wie überall) oder nur der Median."""
    kopf = "| Welt | R-Max, zuerst Läufe ohne Lösung | R-Max, nur Median |\n|---|---|---|\n"
    zeilen = []
    for w in C.WELTEN:
        z = E.finde(zell, "rmax_median", w, "rmax")
        zeilen.append(f"| {C.WELT_NAMEN[w]} | {zelle_text(E.vergleich(zell, w, 'rmax'))} (m = {wahl[w]['rmax']['cfg']['m']}) | "
                      f"{zelle_text(z)} (m = {json.loads(z['cfg'])['m']}) |")
    return kopf + "\n".join(zeilen)


def standard_tabelle(zell, wahl):
    kopf = "| Vorwissen | " + " | ".join(C.WELT_NAMEN[w] for w in C.WELTEN) + " |\n|---|" + "---|" * len(C.WELTEN) + "\n"
    zeilen = [
        "| abgestimmt | " + " | ".join(zelle_text(psrl_abgestimmt(zell, wahl, w)) for w in C.WELTEN) + " |",
        "| Standard: κ = 1/S, Beta(1;1) | " + " | ".join(zelle_text(E.finde(zell, "standard", w, "psrl", E.STANDARD)) for w in C.WELTEN) + " |",
        "| alles ähnlich möglich: κ = 1, Beta(1;1) | " + " | ".join(zelle_text(E.finde(zell, "diffus", w, "psrl", E.DIFFUS)) for w in C.WELTEN) + " |",
    ]
    return kopf + "\n".join(zeilen)


def stell_zellen(zell, wahl):
    """Die Zellen zu den Stellschrauben: feste Neuziehung, Festigkeit n0, Mittelmodell, Gleichstandsschwelle."""
    fest100 = {w: (psrl_abgestimmt(zell, wahl, w), E.finde(zell, "fest100", w, "psrl", dict(wahl[w]["psrl"]["cfg"], regel="fest100")))
               for w in C.WELTEN}
    probe = E.psrl_cfg(C.N0_PROBE_KAPPA, C.N0_PROBE_MU, C.N0, "fest100")
    lager_probe = (E.raster_zelle(zell, "lager2", C.N0_PROBE_KAPPA, C.N0_PROBE_MU), E.finde(zell, "fest100", "lager2", "psrl", probe))
    n0 = {}
    for v in C.N0_PROBE:
        cfg = E.psrl_cfg(C.N0_PROBE_KAPPA, C.N0_PROBE_MU, v)
        n0[v] = E.raster_zelle(zell, "lager2", C.N0_PROBE_KAPPA, C.N0_PROBE_MU) if v == C.N0 else E.finde(zell, "n0", "lager2", "psrl", cfg)
    mittel = {w: {"abgestimmt": E.finde(zell, "mittel", w, "psrl", wahl[w]["psrl"]["cfg"]),
                  "standard": E.finde(zell, "mittel", w, "psrl", E.STANDARD)} for w in C.WELTEN}
    tie = {}
    for mu in C.TIE_PROBE_MU:
        cfg = E.psrl_cfg(1e-4, mu)
        tie[mu] = (E.raster_zelle(zell, "lager2", 1e-4, mu), E.finde(zell, "tie12", "lager2", "psrl", cfg))
    return {"fest100": fest100, "fest100_probe": lager_probe, "n0": n0, "mittel": mittel, "tie": tie}


def karte_hinweis(zell, welt, gewaehlt):
    z = E.finde(zell, "raster", welt, "psrl", gewaehlt)
    std = E.finde(zell, "standard", welt, "psrl", E.STANDARD)
    diffus = E.finde(zell, "diffus", welt, "psrl", E.DIFFUS)
    return (f"Rahmen: abgestimmt ({cfg_text(gewaehlt)}), gewählt auf 30 anderen Zufalls-Seeds, hier {zelle_text(z)} Schritte. "
            f"Kreis: Stelle des Standards (κ = 1/S, μ = 0,5). Der Standard selbst nimmt Beta(1;1) und braucht {zelle_text(std)}; "
            f"mit κ = 1 und Beta(1;1) {zelle_text(diffus)}. In Klammern je Zelle: Läufe ohne Lösung (von 30). "
            f"Alle Zellen mit Festigkeit a + b = 1, Budget {E.tausend(C.AUFGABEN[welt][1])} Schritte.")


def gewaehlt_satz(wahl):
    teile = [f"{C.WELT_NAMEN[w]}: {cfg_text(wahl[w]['psrl']['cfg'])}" for w in _WELT_TABELLE]
    return (f"**Gewählt wurde** für Posterior-Sampling: {'; '.join(teile)}. κ = {E.kappa_text(min(k for k in C.KAPPA if k != '1/S'))} ist der "
            "kleinste Wert des Rasters.")


def uebertrag_cfg(zell, wahl):
    """Die auf den Abstimm-Seeds im Lager mit 2 Räumen gewählte Einstellung, unverändert in 3 und 4 Räumen: {Aufgabe: Zelle}."""
    cfg = wahl["lager2"]["psrl"]["cfg"]
    return {a: E.finde(zell, "raster" if a == "lager2" else "transfer", a, "psrl", cfg) for a in ("lager2", "lager3", "lager4")}


def uebertrag_satz(zell, wahl):
    gut = uebertrag_cfg(zell, wahl)
    return (f"Mit der hier gewählten Einstellung ({cfg_text(wahl['lager2']['psrl']['cfg'])}) statt der festen: Lager mit 3 Räumen "
            f"{zelle_text(gut['lager3'])}, mit 4 Räumen {zelle_text(gut['lager4'])} Schritte.")


def ziehungen_spanne(zell, welt):
    """Kleinster und größter Median der gezogenen Modelle je Lauf über alle μ bei κ aus Reiter 1."""
    werte = [E.raster_zelle(zell, welt, C.KAPPA_REITER1, mu)["median_ziehungen"] for mu in C.MU]
    return min(werte), max(werte)


def ziehungen_satz(zell):
    teile = [f"im {C.WELT_KURZNAME[w]} {E.schritte(lo)} bis {E.schritte(hi)}" for w in C.TAB1_WELTEN for lo, hi in [ziehungen_spanne(zell, w)]]
    return f"Bei κ = 0,001 zieht ein Lauf im Median je nach μ {' und '.join(teile)} Modelle."


def fachteil(zell, wahl):
    s = stell_zellen(zell, wahl)
    lager_neu, lager_fest = s["fest100_probe"]
    fest_zeilen = "\n".join(f"| {C.WELT_NAMEN[w]} | {zelle_text(a)} | {zelle_text(b)} |" for w, (a, b) in s["fest100"].items())
    mittel_zeilen = "\n".join(
        f"| {C.WELT_NAMEN[w]} | {zelle_text(m['abgestimmt'])} | {E.schritte(m['abgestimmt']['median_mittel'])} | {zelle_text(m['standard'])} | "
        f"{E.schritte(m['standard']['median_mittel'])} |" for w, m in s["mittel"].items())
    n0_zeile = ", ".join(f"a + b = {E.dezimal(v)}: {zelle_text(z)}" for v, z in s["n0"].items())
    tie_zeile = "; ".join(f"μ = {E.mu_text(mu)}: {zelle_text(a)} mit 1e-9, {zelle_text(b)} mit 1e-12" for mu, (a, b) in s["tie"].items())
    return f"""
**Was er glaubt.** Je Zustand und Aktion eine Verteilung über die Nachfolger (**Dirichlet**, κ je Nachfolger) und eine über die Chance auf die
Belohnung (**Beta** mit Mittel μ und Festigkeit a + b). Nach jedem Schritt kommt die Beobachtung dazu. Ein gezogenes Modell ist eine Stichprobe
aus diesen Verteilungen.

**κ → 0 heißt nicht „die Welt ist deterministisch“.** Bei besuchten Paaren sind dann nur gesehene Nachfolger möglich; hat ein Paar zwei
verschiedene Ausgänge gezeigt, rechnet er mit beiden. Bei einem nie probierten Paar zieht er irgendeinen einzelnen Nachfolger. Nach **einer**
Beobachtung glaubt er an den gesehenen Nachfolger mit (1 + κ) / (1 + S·κ): bei S = 50 (Lager) und κ = 1/S sind das 51/100, fast ein Münzwurf.

**Wie weit das Vorwissen reicht.** Je Welt über alle 77 Zellen des Rasters κ × μ:

{spanne_tabelle(zell)}

**Vergleich mit anderen Verfahren** (Median der Schritte über 30 Läufe, Zufalls-Seeds 3000 bis 3029; jedes Verfahren auf 1100 bis 1129 abgestimmt,
zuerst die wenigsten Läufe ohne Lösung, dann der kleinste Median). {raster_satz()}

{vergleich_tabelle(zell, wahl)}

{gewaehlt_satz(wahl)}

**R-Max, zwei Arten abzustimmen.** Wählt man die Schwelle m nur nach dem Median, ändert sich mit Rutschen viel: R-Max ist dann schneller, löst aber
in mehr Läufen nicht. Ohne Rutschen ändert sich nichts.

{median_tabelle(zell, wahl)}

**Größere Lager ohne neues Abstimmen** (eine früher für die Reihe festgelegte Einstellung, κ = 0,0001 und μ = 0,001, nicht die hier abgestimmte):

{uebertrag_tabelle(zell, wahl)}

{uebertrag_satz(zell, wahl)}

**Vorwissen ohne Abstimmen** (Median, 30 Läufe):

{standard_tabelle(zell, wahl)}

**Wann neu gezogen wird.** Statt nach Verdopplung alle 100 Schritte, sonst gleiche Einstellung (abgestimmt):

| Welt | nach Verdopplung | alle 100 Schritte |
|---|---|---|
{fest_zeilen}

Im Lager ohne Rutschen mit κ = 0,001, μ = 0,003: {zelle_text(lager_neu)} nach Verdopplung, {zelle_text(lager_fest)} alle 100 Schritte.

**Festigkeit a + b** (Lager ohne Rutschen, κ = 0,001, μ = 0,003; in der App fest 1): {n0_zeile}.

**Gezogene gegen mittlere Strategie.** Gezählt wird die gespielte, gezogene Strategie. Zum Vergleich die Strategie des mittleren Modells (ein Modell
aus den Erwartungswerten):

| Welt | abgestimmt, gezogen | abgestimmt, Mittel | Standard, gezogen | Standard, Mittel |
|---|---|---|---|---|
{mittel_zeilen}

**Gleichstände.** Beste Aktionen sind alle mit Q ≥ Maximum − 1e-9, gewählt wird gleichverteilt. Bei sehr kleinem μ ist fast alles „0“, dann entscheidet
diese Schwelle mit. Gegenprobe im Lager (κ = 0,0001): {tie_zeile}.

**Rechenaufwand.** Eine Neuziehung braucht S · A · S Gamma-Ziehungen für die Übergänge und 2 · S · A für die Belohnungen (S Zustände, A Aktionen).
{ziehungen_satz(zell)}
"""


def grenzen(zell, wahl):
    lo, hi = standard_faktoren(zell, wahl)
    return f"""
1. **„Abgestimmt“ heißt:** κ und μ wurden mit anderen Zufalls-Seeds **derselben Aufgabe** gewählt. Das ist Wissen über die Aufgabe. Wer es nicht hat,
   muss das Vorwissen raten; der Standard (κ = 1/S, Beta(1;1)) brauchte hier das {E.dezimal(lo, 1)}- bis {E.dezimal(hi, 1)}-Fache der abgestimmten Einstellung.
2. **Kleine Aufgaben:** höchstens ein Lager mit 4 Räumen und ein Gang mit 12 Feldern, tabellarisch, eine einzige Belohnung.
3. **Ob kleines μ passt, hängt an der Aufgabe.** In den Lagern mit 2 Räumen liegt es bei κ bis 0,1 vorn, im Gang ohne Rutschen gewinnt großes μ, obwohl auch dort die
   Belohnung selten ist. Bei häufiger Belohnung ist nichts gemessen.
4. **Die Theorie misst etwas anderes:** Die Schranken für Posterior-Sampling aus den genannten Arbeiten (📐) gelten für den Regret im Mittel über das
   Vorwissen, teils für feste Episoden, teils für die mittleren Kosten je Schritt ohne Episoden. Für die Schritte bis gelöst hier sagen sie nichts.
5. **Raster mit 30 Läufen je Zelle** (Zufalls-Seeds 3000 bis 3029), Festigkeit a + b = 1, Budget {E.tausend(C.AUFGABEN['lager2'][1])} Schritte im Lager und
   {E.tausend(C.AUFGABEN['gang12'][1])} im Gang. Zwischen Nachbarzellen kann der Median streuen.
6. **Der Preis ist Rechenzeit:** Jede Neuziehung ist eine volle Planung im gezogenen Modell.
"""


MATHE = r"""
**Aufgabe.** Zustände $s$, Aktionen $a$, Übergänge $P(s' \mid s,a)$, Belohnung 1 nur am Ziel, Abzinsung $\gamma = 0{,}99$, keine Episodengrenze:
nach der Belohnung geht es am Start weiter.

**Vorwissen.** Für jedes Paar $(s,a)$ unabhängig

$$P(\cdot \mid s,a) \sim \mathrm{Dirichlet}(\kappa, \dots, \kappa), \qquad r(s,a) \sim \mathrm{Beta}(a_0, b_0), \qquad \mu = \frac{a_0}{a_0 + b_0}.$$

**Posterior.** Mit den Zählungen $n(s,a,s')$, der Zahl der Belohnungen $R(s,a)$ und der Besuche $N(s,a)$:

$$P \mid D \sim \mathrm{Dirichlet}(\kappa + n), \qquad r \mid D \sim \mathrm{Beta}(a_0 + R,\; b_0 + N - R).$$

**Ablauf.** (1) Ziehe $\tilde P, \tilde r$ aus dem Posterior. (2) Löse das gezogene Modell mit Politikiteration. (3) Folge der gierigen Strategie,
Gleichstände gleichverteilt. (4) Neu ziehen, sobald ein Besuchszähler sich mehr als verdoppelt hat (auch von 0 auf 1) oder die Phase länger ist als
die vorige.

**Literatur** (in Teilen gelesen, die hier genutzten Stellen am Volltext):

* Osband, Van Roy, Russo (2013), *(More) Efficient Reinforcement Learning via Posterior Sampling*, arXiv:1306.0940: eine Welt aus dem Posterior ziehen und
  darin optimal handeln; Schranke für den Regret im Mittel über das Vorwissen, bei festen Episoden.
* Ouyang, Gagrani, Nayyar, Jain (2017), *Learning Unknown Markov Decision Processes: A Thompson Sampling Approach*, arXiv:1709.04570: neu ziehen, wenn
  ein Besuchszähler sich mehr als verdoppelt hat oder die Phase länger wird als die vorige; Schranke derselben Art für die mittleren Kosten je Schritt ohne
  Episoden (die Kostenfunktion gilt dort als bekannt).
"""
