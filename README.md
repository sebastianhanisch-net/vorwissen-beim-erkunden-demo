# Suchen oder bleiben? – Posterior-Sampling und sein Vorwissen

Ein Roboter sucht in einem kleinen Lager das Ziel. Nur dort gibt es eine Belohnung, und er weiß nicht, wo es liegt. Er nutzt **Posterior-Sampling**: Er zieht sich aus allem, was er gesehen hat, eine mögliche Welt und handelt so, als wäre sie die echte. Was muss er **vorher** für möglich halten, damit daraus gezieltes Suchen wird?

**[→ Demo live ausprobieren](https://sebastianhanisch-vorwissen-beim-erkunden-demo.streamlit.app/)** · [GitHub](https://github.com/sebastianhanisch-net/vorwissen-beim-erkunden-demo)

Teil der Reihe „Erkunden bei seltener Belohnung“: [Würfeln reicht nicht](https://github.com/sebastianhanisch-net/wuerfeln-reicht-nicht-demo), [Woher kommt der Antrieb?](https://github.com/sebastianhanisch-net/zaehler-oder-optimismus-demo), [Das Unbekannte zuerst: R-Max](https://github.com/sebastianhanisch-net/rmax-demo), [Neugier und das Flackerlicht](https://github.com/sebastianhanisch-net/neugier-flackerlicht-demo) und [Welches Verfahren, wenn die Belohnung selten ist?](https://github.com/sebastianhanisch-net/erkunden-verfahrenswahl-demo).

## Was man sieht

1. **Suchen oder bleiben?** Zwei Balken über μ (der erwarteten Belohnung einer nie probierten Aktion): Schritte bis zur ersten Belohnung und Schritte danach bis gelöst, dazu die Gesamtzahl und zwei Vergleichslinien. Wählbar: Lager oder Gang.
2. **Das ganze Vorwissen:** eine Karte über κ (rechnet er mit nie Gesehenem?) und μ für Lager, Gang, Gang mit Rutschen und Lager mit Rutschen.
3. **Ein Lauf:** live im Lager, mit Bild der besuchten Felder vor und nach dem ersten Fund.

## Kernaussage

**Das Vorwissen lenkt die Erkundung, zusammen mit der Regel, wann neu gezogen wird.** Im Lager (2 Räume, ohne Rutschen, κ = 0,001) findet, wer in jeder nie probierten Aktion eine Belohnung erwartet (μ = 0,99), die erste Belohnung früh (Median 169 Schritte) und ist erst nach 5 834 Schritten gelöst. Wer die Belohnung für selten hält (μ = 0,001), findet sie später (257) und ist schon nach 372,5 Schritten gelöst. Im Gang ist es umgekehrt: Dort ist hohes Zutrauen am schnellsten (μ = 0,99: 104,5 Schritte; μ = 0,001: 584).

Voraussetzungen: Raster κ × μ mit Festigkeit a + b = 1, neues Modell nach Verdopplung eines Besuchszählers, 30 Läufe je Zelle (Zufalls-Seeds 3000 bis 3029), Median.

## Modell

* **Vorwissen:** je Zustand und Aktion eine Dirichlet-Verteilung über die Nachfolger (κ je Nachfolger) und eine Beta-Verteilung über die Chance auf die Belohnung (Mittel μ, Festigkeit a + b = 1). Jede Beobachtung kommt dazu.
* **Handeln:** Er zieht ein ganzes Modell, rechnet darin die beste Strategie aus und folgt ihr.
* **Neu ziehen:** sobald ein Besuchszähler sich mehr als verdoppelt hat (auch von 0 auf 1) oder die Phase länger ist als die vorige.
* **Gelöst:** die Strategie des gezogenen Modells ist gut genug **und** die Belohnung wurde schon gesehen. Gut genug heißt im Lager: in der echten Welt mindestens 95 % des besten Werts; im Gang: auf jedem Feld genau die richtige Aktion. Gezählt werden Schritte in der Welt.

Formeln stehen im 📐-Expander der App.

## Messaufbau

* **Aufgaben:** Gang aus 12 Feldern (mit und ohne Rutschen), Lager mit 2 Räumen (mit und ohne Rutschen), Lager mit Schlüssel (die Tür zum Ziel ist verschlossen, der Schlüssel liegt im ersten Raum), Lager mit 3 und 4 Räumen. Abzinsung 0,99; Budget 100 000 Schritte je Lauf im Lager, 200 000 im Gang.
* **Abstimmen und Messen:** jedes Verfahren auf den Zufalls-Seeds 1100 bis 1129 gewählt (zuerst die wenigsten Läufe ohne Lösung, dann der kleinste Median), gemessen auf 3000 bis 3029. Die Raster sind ungleich groß: Posterior-Sampling 77 Einstellungen (Lager mit Schlüssel 15), R-Max 13, MBIE-EB 18, Q-Learning 24 mit hohem Startwert und 32 mit Zufallszügen.
* **Rohdaten:** jeder Lauf eine Zeile in `daten/vbe_roh.csv`. `python tools/vbe_messen.py alles` ergänzt nur fehlende Läufe und baut die Tabellen neu; `python tools/vbe_messen.py alles --neu` löscht die Datei und rechnet alle Läufe neu (mehrere Stunden).

## Befunde (gemessen)

Alle Zahlen: Median der Schritte über 30 Läufe (Zufalls-Seeds 3000 bis 3029), „ohne“ = Läufe ohne Lösung im Budget.

### Die Spanne des Vorwissens

| Welt | beste Zelle | schlechteste Zelle | Zellen unter 1,5 × R-Max | Zellen mit Läufen ohne Lösung |
|---|---|---|---|---|
| Lager (2 Räume) | 303 (κ = 0,000001, μ = 0,001) | 19 016 (κ = 1, μ = 0,0001) | 6 von 77 | 4 |
| Gang | 104,5 (κ = 0,001, μ = 0,99) | 3 392 (κ = 1, μ = 0,00001) | 11 von 77 | 0 |
| Gang mit Rutschen | 201 (κ = 0,0001, μ = 0,25) | 5 316 (κ = 1/S, μ = 0,00001) | 50 von 77 | 17 |
| Lager mit Rutschen | 438,5 (κ = 0,000001, μ = 0,001) | 25 390 (κ = 1, μ = 0,001) | 18 von 77 | 8 |

* **Im Lager (ohne Rutschen)** reicht die Spanne von 303 bis 19 016 Schritten, das 62,8-Fache. In den sechs Zeilen mit κ ≤ 0,1 liegt das beste μ bei höchstens 0,003; bei κ = 1 (alle Nachfolger ähnlich gut möglich) liegt jedes μ zwischen 15 596,5 und 19 016.
* **Im Gang (ohne Rutschen)** ist es umgekehrt: In jeder der sieben κ-Zeilen liegt das beste μ bei 0,9 oder 0,99. Nach dem Fund ist dort kaum noch etwas zu tun (bei κ = 0,001 höchstens 13 Schritte im Median, bei jedem μ).

### Vergleich mit anderen Verfahren

| Aufgabe | Posterior-Sampling (abgestimmt) | R-Max | MBIE-EB | Q-Learning, hoher Startwert | Q-Learning, Zufallszüge |
|---|---|---|---|---|---|
| Gang | 107 | 90 (m = 1) | 90 | 135 | 15 497,5 |
| Gang mit Rutschen | 268 | 630 (m = 5) | 186 (2 ohne) | 253,5 | 13 164 |
| Lager (2 Räume) | 303 | 256,5 (m = 1) | 256,5 | 1 621 | 2 960,5 |
| Lager mit Rutschen | 438,5 | 747 (1 ohne) (m = 3) | 311 | 18 596,5 | 3 694 |
| Lager mit Schlüssel | 487,5 | 382 (m = 1) | nicht gemessen | 3 124 | 5 446,5 |

Posterior-Sampling braucht abgestimmt im Lager (2 Räume) das 1,2-Fache von R-Max (303 gegen 256,5 Schritte) und im Gang ebenfalls das 1,2-Fache (107 gegen 90). Mit Rutschen liegt es vor R-Max (268 gegen 630 im Gang, 438,5 gegen 747 im Lager), aber hinter MBIE-EB (186 mit 2 Läufen ohne Lösung; 311). Im Gang mit Rutschen entscheiden 30 Läufe die Reihenfolge zwischen Posterior-Sampling und dem Q-Lerner mit hohem Startwert nicht (auf den Mess-Seeds 268 gegen 253,5).

**Gewählt wurde** für Posterior-Sampling: Gang: κ = 0,0001, μ = 0,9; Gang mit Rutschen: κ = 0,001, μ = 0,5; Lager (2 Räume): κ = 0,000001, μ = 0,001; Lager mit Rutschen: κ = 0,000001, μ = 0,001; Lager mit Schlüssel: κ = 0,000001, μ = 0,001. κ = 0,000001 ist der kleinste Wert des Rasters.

### R-Max, zwei Arten abzustimmen

| Welt | R-Max, zuerst Läufe ohne Lösung | R-Max, nur Median |
|---|---|---|
| Lager (2 Räume) | 256,5 (m = 1) | 256,5 (m = 1) |
| Gang | 90 (m = 1) | 90 (m = 1) |
| Gang mit Rutschen | 630 (m = 5) | 288,5 (13 ohne) (m = 2) |
| Lager mit Rutschen | 747 (1 ohne) (m = 3) | 514 (6 ohne) (m = 2) |

Nur nach dem Median gewählt ist R-Max im Gang mit Rutschen schon nach 288,5 Schritten fertig, löst aber in 13 von 30 Läufen nicht; im Lager mit Rutschen nach 514 Schritten bei 6 von 30. Posterior-Sampling (268 und 438,5, kein Lauf ohne Lösung) liegt auch gegen dieses R-Max vorn, der Abstand ist aber kleiner.

### Größere Lager ohne neues Abstimmen

Eine früher für die Reihe festgelegte Einstellung (κ = 0,0001, μ = 0,001; nicht die hier abgestimmte), unverändert:

| Lager | Posterior-Sampling | R-Max (abgestimmt) | Q-Learning, hoher Startwert (abgestimmt) |
|---|---|---|---|
| Lager (2 Räume) | 328,5 | 256,5 | 1 621 |
| Lager (3 Räume) | 621 | 394 | 4 604,5 (1 ohne) |
| Lager (4 Räume) | 926 | 524 | 8 046 (1 ohne) |

R-Max und der Q-Lerner sind hier je Lager abgestimmt, Posterior-Sampling nicht. Auf den 30 Mess-Seeds braucht es in 3 und 4 Räumen das 1,6- und 1,8-Fache von R-Max. Mit der hier gewählten Einstellung (κ = 0,000001, μ = 0,001) statt der festen: Lager mit 3 Räumen 570,5, mit 4 Räumen 846,5 Schritte.

### Ohne Abstimmen

| Vorwissen | Lager (2 Räume) | Gang | Gang mit Rutschen | Lager mit Rutschen |
|---|---|---|---|---|
| abgestimmt | 303 | 107 | 268 | 438,5 |
| Standard: κ = 1/S, Beta(1;1) | 5 021,5 | 196,5 | 456 | 6 211,5 |
| alles ähnlich möglich: κ = 1, Beta(1;1) | 16 114,5 | 717 | 954 | 24 065 |

Der Standard (κ = 1/S, Beta(1;1)) braucht im Lager das 16,6-Fache der abgestimmten Einstellung (mit Rutschen das 14,2-Fache), im Gang das 1,8-Fache (mit Rutschen das 1,7-Fache).

## Was sonst zählt

* **Wann neu gezogen wird.** Alle 100 Schritte statt nach Verdopplung (sonst gleiche, abgestimmte Einstellung) ist in allen vier Welten langsamer: Lager 6 001 statt 303, Gang 1 056 statt 107, Gang mit Rutschen 901 statt 268, Lager mit Rutschen 3 551 statt 438,5.
* **Festigkeit a + b** (Lager ohne Rutschen, κ = 0,001, μ = 0,003): 0,02 / 0,1 / 1 / 5 / 20 brauchen 407,5 / 387 / 402 / 506 / 798,5 Schritte. In der App ist sie fest 1.
* **Gezogene gegen mittlere Strategie.** Gezählt wird die gespielte, gezogene Strategie. Die Strategie des mittleren Modells liegt bei der abgestimmten Einstellung zwischen −4 % und +14 % davon; beim Standard ist die gezogene im Lager viel strenger (5 021,5 gegen 2 140,5, mit Rutschen 6 211,5 gegen 2 603,5).
* **Gleichstände** bei sehr kleinem μ: Die Schwelle 1e-12 statt 1e-9 ändert im Lager (κ = 0,0001) wenig (517,5 → 498,5 bei μ = 0,00001; 426,5 → 418,5 bei μ = 0,0001).

## Ehrliche Grenzen

* **„Abgestimmt“ heißt:** κ und μ wurden mit anderen Zufalls-Seeds **derselben Aufgabe** gewählt. Das ist Wissen über die Aufgabe.
* **Kleine Aufgaben:** höchstens ein Lager mit 4 Räumen und ein Gang mit 12 Feldern, tabellarisch, eine einzige Belohnung.
* **Ob kleines μ passt, hängt an der Aufgabe.** In den Lagern mit 2 Räumen liegt es bei κ bis 0,1 vorn, im Gang ohne Rutschen gewinnt großes μ, obwohl auch dort die Belohnung selten ist. Bei häufiger Belohnung ist nichts gemessen.
* **Theorie:** Die Schranken für Posterior-Sampling aus den zwei unten genannten Arbeiten gelten für den Regret im Mittel über das Vorwissen, teils für feste Episoden (Osband u. a.), teils für die mittleren Kosten je Schritt ohne Episoden (Ouyang u. a., die Kostenfunktion gilt dort als bekannt). Für die Schritte bis gelöst hier sagen sie nichts.
* **30 Läufe je Zelle:** Zwischen Nachbarzellen kann der Median streuen.
* **Rechenzeit:** Jede Neuziehung ist eine volle Planung im gezogenen Modell; dieser Preis steht nicht in der Zahl der Schritte.

## Literatur

In Teilen gelesen (die genutzten Stellen am Volltext):

* Osband, Van Roy, Russo (2013), *(More) Efficient Reinforcement Learning via Posterior Sampling*, arXiv:1306.0940: das Verfahren und eine Regret-Schranke bei festen Episoden.
* Ouyang, Gagrani, Nayyar, Jain (2017), *Learning Unknown Markov Decision Processes: A Thompson Sampling Approach*, arXiv:1709.04570: die Regel zum Neuziehen und eine Regret-Schranke ohne Episoden.

## Tests

`pytest tests/` rechnet Handinstanz, Eigenschaften, ein Orakel für die Ziehungen (gegen die geschlossenen Formeln und gegen `numpy.random`), die Verdikte, die Oberfläche und die Zahlen dieser README gegen `daten/`. Gegenläufe mit Posterior-Sampling prüfen nur ein Band, weil die Ziehungen an der Rundung der Plattform hängen.

## Dateistruktur

| Datei | Zweck |
|---|---|
| `app.py` | Streamlit-App |
| `vbe_constants.py` | Raster, Aufgaben, Voreinstellungen |
| `vbe_evaluation.py` | Zellen aus den Rohzeilen, Abstimmen, Verdikte |
| `vbe_texte.py` | Texte und Tabellen der App |
| `vbe_lauf.py` | ein Lauf mit Besuchsbild |
| `vbe_visualization.py` | Plotly-Abbildungen |
| `vbe_presets.py`, `vbe_layout.py`, `modul_frisch.py` | Seitenleiste, Permalink, fester Kopf |
| `ek_welt.py`, `ek_lerner.py`, `ek_mess.py`, `ek_bonus.py`, `ek_mbie.py`, `ek_raster.py`, `rw_rng.py` | gemeinsamer Kern der Reihe (unverändert kopiert) |
| `tools/vbe_messen.py` | rechnet die Dateien in `daten/` neu |
| `daten/` | Rohläufe (`vbe_roh.csv`), Zellen (`vbe_zellen.csv`), gewählte Einstellungen (`vbe_abgestimmt.json`) |
| `tests/` | Tests |

## Bewusst nicht umgesetzt

Festigkeit a + b als Regler in der App (fest 1, nur im Fachteil verglichen), häufige Belohnungen, Funktionsapproximation statt Tabellen.

## Lokal ausführen

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```

Gebaut mit Streamlit, Plotly und NumPy.

---

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zur Reihe: [Erkunden bei seltener Belohnung](https://sebastianhanisch.net/konzepte-erkunden.html).
