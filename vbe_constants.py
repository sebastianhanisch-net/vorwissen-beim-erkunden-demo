"""Konstanten der Demo: Aufgaben, Raster des Vorwissens, Seeds, Voreinstellungen, Farben.

Die Aufgaben und Budgets stammen aus `ek_raster.py` (gemeinsam in der Reihe), damit dieselbe Zelle in jeder Demo der Reihe dieselbe Zahl hat."""

from ek_raster import AUFGABEN, FEST, RASTER  # noqa: F401  (RASTER und FEST werden weitergereicht)

# --- Welten ----------------------------------------------------------------------------------------------------------------------
# Die vier Welten der Reiter 1 bis 2 (Schlüssel wie in ek_raster.AUFGABEN).
WELTEN = ("lager2", "gang12", "gang12p", "lager2p")
WELT_NAMEN = {
    "gang12": "Gang",
    "gang12p": "Gang mit Rutschen",
    "lager2": "Lager (2 Räume)",
    "lager2p": "Lager mit Rutschen",
    "lager2s": "Lager mit Schlüssel",
    "lager3": "Lager (3 Räume)",
    "lager4": "Lager (4 Räume)",
}
WELT_KURZNAME = {"lager2": "Lager", "gang12": "Gang"}
WELT_KURZ = {
    "gang12": "Gang aus 12 Feldern, 2 Aktionen; ein falscher Schritt führt an den Anfang.",
    "gang12p": "Wie der Gang, aber in 10 % der Schritte führt der Zufall die andere Aktion aus.",
    "lager2": "Zwei Räume zu je 5 × 5 Feldern, eine Tür, 4 Aktionen; Start links unten, Ziel rechts oben.",
    "lager2p": "Wie das Lager, aber in 10 % der Schritte rutscht der Roboter quer zur gewählten Richtung.",
}
TAB1_WELTEN = ("lager2", "gang12")          # Reiter 1: Suchen oder bleiben
LAUF_WELT = "lager2"                        # Reiter 3: ein Lauf live
LAUF_BUDGET = AUFGABEN[LAUF_WELT][1]

# --- Vorwissen -------------------------------------------------------------------------------------------------------------------
KAPPA = (1e-6, 1e-4, 1e-3, 0.01, "1/S", 0.1, 1.0)       # Dirichlet-Parameter je Nachfolger; "1/S" = 1 / Zahl der Zustände
MU = (1e-5, 1e-4, 1e-3, 3e-3, 0.01, 0.03, 0.1, 0.25, 0.5, 0.9, 0.99)   # erwartete Belohnung einer nie probierten Aktion
KAPPA_LIVE = (1e-4, 1e-3, 0.01, "1/S", 0.1, 1.0)
KAPPA_REITER1 = 1e-3                                     # Reiter 1 hält κ fest
N0 = 1.0                                                 # Festigkeit des Belohnungsglaubens (a + b)
N0_PROBE = (0.02, 0.1, 1.0, 5.0, 20.0)
N0_PROBE_KAPPA, N0_PROBE_MU = 1e-3, 3e-3
TIE_PROBE_MU = (1e-5, 1e-4)                              # Gleichstandsschwelle 1e-12 statt 1e-9 (κ = 1e-4)

# Lager mit Schlüssel: kleineres Raster (nur zum Abstimmen)
KAPPA_SCHLUESSEL = (1e-6, 1e-4, 1e-3)
MU_SCHLUESSEL = (1e-5, 1e-4, 1e-3, 3e-3, 0.01)

SEEDS_ABSTIMMEN = tuple(range(1100, 1130))
SEEDS_MESSEN = tuple(range(3000, 3030))
MAL_RMAX = 1.5                                           # Zählschwelle der Verdikte: höchstens 1,5-mal so viele Schritte wie R-Max

# Vergleichsverfahren je Aufgabe (abgestimmt wie alle: erst Ausfälle, dann Median)
VERGLEICH = {
    "gang12": ("rmax", "opt", "eps", "mbie"),
    "gang12p": ("rmax", "opt", "eps", "mbie"),
    "lager2": ("rmax", "opt", "eps", "mbie"),
    "lager2p": ("rmax", "opt", "eps", "mbie"),
    "lager2s": ("rmax", "opt", "eps"),
    "lager3": ("rmax", "opt", "eps"),
    "lager4": ("rmax", "opt", "eps"),
}
VERFAHREN_NAMEN = {"psrl": "Posterior-Sampling", "rmax": "R-Max", "opt": "Q-Learning mit hohem Startwert",
                   "eps": "Q-Learning mit Zufallszügen", "mbie": "MBIE-EB"}

ROH_DATEI = "daten/vbe_roh.csv"
ZELLEN_DATEI = "daten/vbe_zellen.csv"
WAHL_DATEI = "daten/vbe_abgestimmt.json"

# --- Darstellung -----------------------------------------------------------------------------------------------------------------
FARBE_ERST = "#4c78a8"          # bis zur ersten Belohnung
FARBE_DANACH = "#f58518"        # danach
FARBE_GESAMT = "#222222"
FARBE_RMAX = "#2F6B65"
FARBE_OPT = "#b279a2"

# --- Voreinstellungen ------------------------------------------------------------------------------------------------------------
# Jede Voreinstellung nennt nur, was vom Standard abweicht (vbe_presets setzt jeden Regler, sonst den Standard).
DEFAULT_WELT1, DEFAULT_MU1 = "lager2", 0.5
DEFAULT_WELT2 = "lager2"
DEFAULT_KAPPA3, DEFAULT_MU3, DEFAULT_SEED = 1e-3, 0.5, 3000

PRESETS = {
    "Sucht lange weiter": {},
    "Belohnung ist selten": {"mu1": 3e-3, "mu3": 3e-3},
    "Gang: viel Zutrauen": {"welt1": "gang12", "mu1": 0.99, "welt2": "gang12"},
    "Rechnet mit allem": {"kappa3": 1.0, "mu3": 0.99},
}
PRESET_HELP = {
    "Sucht lange weiter": "Lager: μ = 0,5. Er findet die Belohnung früh und braucht danach noch lange, bis er gelöst hat.",
    "Belohnung ist selten": "Lager: μ = 0,003. Er hält eine Belohnung für selten und ist nach dem Fund bald fertig.",
    "Gang: viel Zutrauen": "Gang: μ = 0,99. Dort ist nach dem Fund kaum noch etwas zu tun; hohes Zutrauen findet früher.",
    "Rechnet mit allem": "Lager: κ = 1 und μ = 0,99. Er hält jeden Ausgang und eine Belohnung überall für gut möglich.",
}
