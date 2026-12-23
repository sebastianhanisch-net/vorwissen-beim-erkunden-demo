"""Die Bilder der Demo (Plotly). Alle Achsen sind fest, damit Wischen auf dem Telefon die Seite scrollt."""

import math

import plotly.graph_objects as go
from plotly.subplots import make_subplots

import vbe_constants as C
import vbe_evaluation as E
from vbe_lauf import BREITE, HOEHE


def _fest(fig, hoehe):
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    fig.update_layout(height=hoehe, margin=dict(l=10, r=10, t=10, b=10), dragmode=False)
    return fig


def _wert(x):
    return None if x == math.inf else x


def suchen_bild(zeile, rmax_median, opt_median, gewaehlt):
    """Reiter 1: je μ zwei Balken (bis zur ersten Belohnung, danach bis gelöst), dazu der Median zusammen und zwei Vergleichslinien.
    `zeile`: {μ: Zelle} in der Reihenfolge der μ."""
    mus = list(zeile)
    namen = [E.mu_text(m) for m in mus]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=namen, y=[_wert(zeile[m]["median_treffer"]) for m in mus], name="bis zur ersten Belohnung", marker_color=C.FARBE_ERST,
                         hovertemplate="μ = %{x}<br>erste Belohnung: %{y} Schritte<extra></extra>"))
    fig.add_trace(go.Bar(x=namen, y=[_wert(zeile[m]["median_danach"]) for m in mus], name="danach bis gelöst", marker_color=C.FARBE_DANACH,
                         hovertemplate="μ = %{x}<br>danach: %{y} Schritte<extra></extra>"))
    fig.add_trace(go.Scatter(x=namen, y=[_wert(zeile[m]["median"]) for m in mus], name="zusammen: gelöst nach", mode="markers",
                             marker=dict(symbol="diamond", size=11, color=C.FARBE_GESAMT, line=dict(color="white", width=1)),
                             hovertemplate="μ = %{x}<br>gelöst nach %{y} Schritten<extra></extra>"))
    for wert, name, farbe, strich in ((rmax_median, "R-Max: gelöst nach", C.FARBE_RMAX, "solid"),
                                      (opt_median, "Q-Learning mit hohem Startwert", C.FARBE_OPT, "dash")):
        fig.add_trace(go.Scatter(x=namen, y=[wert] * len(namen), name=name, mode="lines", line=dict(color=farbe, dash=strich, width=2),
                                 hovertemplate=f"{name}: {E.schritte(wert)} Schritte<extra></extra>"))
    i = mus.index(gewaehlt)
    fig.add_vrect(x0=i - 0.5, x1=i + 0.5, fillcolor="rgba(128,128,128,0.18)", line_width=0, layer="below")
    fig.update_layout(barmode="group", legend=dict(orientation="h", y=1.02, yanchor="bottom"),
                      xaxis=dict(title="μ: Wie oft erwartet er eine Belohnung?", type="category"), yaxis=dict(title="Schritte (Median)", rangemode="tozero"))
    fest = _fest(fig, 440)
    fest.update_layout(margin=dict(l=10, r=10, t=70, b=10))
    return fest


def _kurz(x):
    if x == math.inf:
        return "nie"
    if x >= 10_000:
        return f"{x / 1000:.0f}k"
    if x >= 1000:
        return f"{x / 1000:.1f}k".replace(".", ",")
    return f"{x:.0f}"


def karte_bild(matrix, budget, abgestimmt):
    """Reiter 2: Median über κ × μ, Farbe logarithmisch. `matrix`: {(κ, μ): Zelle}; `abgestimmt` = (κ, μ) der gewählten Einstellung."""
    kappas, mus = list(C.KAPPA), list(C.MU)
    xn = [E.mu_text(m) for m in mus]
    yn = [E.kappa_text(k) for k in kappas]
    z, text, info = [], [], []
    for k in kappas:
        zr, tr, ir = [], [], []
        for m in mus:
            c = matrix[(k, m)]
            zr.append(math.log10(min(c["median"], budget)))
            tr.append(_kurz(c["median"]) + (f"<br>({c['nie']})" if c["nie"] else ""))
            ir.append(f"κ = {E.kappa_text(k)}, μ = {E.mu_text(m)}<br>gelöst nach {E.schritte(c['median'])} Schritten (Median)"
                      f"<br>{E.ausfall_text(c['nie'], c['n'])}")
        z.append(zr)
        text.append(tr)
        info.append(ir)
    flach = [w for zr in z for w in zr]
    stufen = [v for v in (100, 300, 1000, 3000, 10_000, 30_000, 100_000, 200_000) if min(flach) <= math.log10(v) <= max(flach)]
    fig = go.Figure(go.Heatmap(x=xn, y=yn, z=z, text=text, texttemplate="%{text}", customdata=info, hovertemplate="%{customdata}<extra></extra>",
                               colorscale="YlOrRd", zmin=min(flach), zmax=max(flach),
                               colorbar=dict(title=dict(text="Schritte", side="top"), tickvals=[math.log10(v) for v in stufen],
                                             ticktext=[E.tausend(v) for v in stufen])))
    k_a, m_a = abgestimmt
    fig.add_trace(go.Scatter(x=[E.mu_text(m_a)], y=[E.kappa_text(k_a)], mode="markers", name="abgestimmt", hoverinfo="skip",
                             marker=dict(symbol="square-open", size=44, color="#1f77b4", line=dict(width=4))))
    fig.add_trace(go.Scatter(x=[E.mu_text(0.5)], y=[E.kappa_text("1/S")], mode="markers", name="Stelle des Standards", hoverinfo="skip",
                             marker=dict(symbol="circle-open", size=44, color="#222222", line=dict(width=3, color="#222222"))))
    fig.update_layout(legend=dict(orientation="h", y=1.02, yanchor="bottom"),
                      xaxis=dict(title="μ: Wie oft erwartet er eine Belohnung?", type="category"),
                      yaxis=dict(title="κ: Rechnet er mit nie Gesehenem?", type="category", autorange="reversed"))
    fig = _fest(fig, 470)
    fig.update_layout(margin=dict(l=10, r=10, t=50, b=10))
    return fig


def lager_bild(lauf):
    """Reiter 3: Besuche je Feld, links bis zur ersten Belohnung, rechts danach bis zum Ende des Laufs."""
    fig = make_subplots(rows=1, cols=2, subplot_titles=("bis zur ersten Belohnung", "danach, bis gelöst"), horizontal_spacing=0.04)
    hoechst = max(max(lauf["vor"]), max(lauf["nach"]), 1)
    feld, tuer, start, ziel = lauf["feld"], lauf["tuer"], lauf["start"], lauf["ziel"]
    for spalte, besuche in ((1, lauf["vor"]), (2, lauf["nach"])):
        z = [[None] * BREITE for _ in range(HOEHE)]
        info = [["Wand"] * BREITE for _ in range(HOEHE)]
        for s, (x, y) in enumerate(feld):
            z[y][x] = math.log10(besuche[s] + 1)
            info[y][x] = f"Besuche: {E.tausend(besuche[s])}"
        z[ziel[1]][ziel[0]] = 0.0
        info[ziel[1]][ziel[0]] = "Ziel"
        fig.add_trace(go.Heatmap(z=z, customdata=info, hovertemplate="%{customdata}<extra></extra>", colorscale="Blues", zmin=0.0,
                                 zmax=math.log10(hoechst + 1), showscale=False, xgap=2, ygap=2), row=1, col=spalte)
        for (x, y), name in ((start, "Start"), (ziel, "Ziel"), (tuer, "Tür")):
            fig.add_annotation(x=x, y=y, text=name, showarrow=False, font=dict(color="black"), bgcolor="rgba(255,255,255,0.85)", row=1, col=spalte)
        fig.update_xaxes(showticklabels=False, showgrid=False, zeroline=False, range=[-0.5, BREITE - 0.5], row=1, col=spalte)
        fig.update_yaxes(showticklabels=False, showgrid=False, zeroline=False, range=[HOEHE - 0.5, -0.5], row=1, col=spalte,
                         scaleanchor="x" if spalte == 1 else "x2", scaleratio=1)
    fig.update_layout(plot_bgcolor="rgba(120,120,120,0.55)", showlegend=False)
    fig = _fest(fig, 280)
    fig.update_layout(margin=dict(l=5, r=5, t=30, b=5))
    return fig
