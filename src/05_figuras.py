"""Gera as figuras da apresentação (PNG 2x) em reports/figuras/."""
import json
import sys
from io import BytesIO
from pathlib import Path

import geopandas as gpd
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

sys.path.insert(0, str(Path(__file__).parent))
from config import DATA, REPORTS  # noqa: E402

FIG = REPORTS / "figuras"
FIG.mkdir(parents=True, exist_ok=True)

INK, INK2, GRID, BASE, SURF = "#191919", "#5B6168", "#E7E7E7", "#C2C2C2", "#FBFBF8"
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#9AA0A6"
mpl.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 15, "axes.edgecolor": BASE,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
    "axes.spines.right": False, "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
    "axes.titlesize": 16, "axes.titlecolor": INK,
})


def salva(fig, nome):
    fig.savefig(FIG / f"{nome}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_salario(seg):
    d = seg[seg.dimensao == "faixa_salario"].copy()
    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(d))
    ax.bar(x, d.cobertura * 100, width=0.62, color=BLUE, zorder=2)
    for i, (c, r) in enumerate(zip(d.cobertura, d.rem)):
        ax.text(i, c * 100 + 0.8, f"{c*100:.0f}%", ha="center", va="bottom", color=INK, fontsize=17, fontweight="bold")
    ax.set_xticks(x, [f"{g}\nR$ {r:,.0f}".replace(",", ".") for g, r in zip(d.grupo, d.rem)], fontsize=13)
    ax.set_ylabel("Cobertura empresarial (% dos vínculos)")
    ax.set_ylim(0, 45)
    ax.yaxis.grid(True, color=GRID, zorder=0)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Municípios agrupados em quintis do salário típico (mediana do grupo)")
    salva(fig, "cobertura_por_salario")


def fig_efeitos(ef):
    keep = ["ln_rem", "sh_fem", "sh_transporte", "sh_servicos_empresas", "sh_construcao", "sh_industria",
            "ln_pop", "sh_grande", "sh_micro", "sh_agro", "ln_vinc_hab", "sh_saude_social"]
    nomes = {
        "ln_rem": "Salário típico +10%", "sh_fem": "Mulheres +10 p.p.", "sh_transporte": "Transporte +10 p.p.",
        "sh_servicos_empresas": "Serviços a empresas +10 p.p.", "sh_construcao": "Construção +10 p.p.",
        "sh_industria": "Indústria +10 p.p.", "ln_pop": "População ×2", "sh_grande": "Estab. 100+ func. +10 p.p.",
        "sh_micro": "Estab. <20 func. +10 p.p.", "sh_agro": "Agropecuária +10 p.p.",
        "ln_vinc_hab": "Empregos por habitante +10%", "sh_saude_social": "Saúde e assist. social +10 p.p.",
    }
    d = ef.set_index("variavel").loc[keep[::-1]].reset_index()
    fig, ax = plt.subplots(figsize=(9, 6.2))
    y = np.arange(len(d))
    sig = (d.ic_lo > 0) | (d.ic_hi < 0)
    cor = np.where(d.variavel == "ln_rem", ORANGE, np.where(sig, BLUE, GRAY))
    ax.hlines(y, d.ic_lo, d.ic_hi, color=cor, lw=2.5, zorder=2)
    ax.scatter(d.efeito_pct, y, s=90, color=cor, zorder=3, edgecolor=SURF, linewidth=2)
    ax.axvline(0, color=BASE, lw=1.5, zorder=1)
    ax.set_yticks(y, [nomes[v] for v in d.variavel], fontsize=14)
    for yi, e in zip(y, d.efeito_pct):
        ax.text(max(d.ic_hi.max(), 0) + 3, yi, f"{e:+.0f}%", va="center", ha="left", fontsize=14, color=INK)
    ax.set_xlabel("Variação na cobertura esperada (%, IC 95%) — setores comparados ao comércio")
    ax.xaxis.grid(True, color=GRID, zorder=0)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(min(d.ic_lo.min(), 0) - 3, d.ic_hi.max() + 12)
    salva(fig, "efeitos")


def malha():
    cache = DATA / "malha_sul.geojson"
    if not cache.exists():
        gs = []
        for uf in [41, 42, 43]:
            url = (f"https://servicodados.ibge.gov.br/api/v3/malhas/estados/{uf}"
                   "?formato=application/vnd.geo+json&intrarregiao=municipio&qualidade=intermediaria")
            r = requests.get(url, timeout=180)
            r.raise_for_status()
            gs.append(gpd.read_file(BytesIO(r.content)))
        g = pd.concat(gs)
        g.to_file(cache, driver="GeoJSON")
    g = gpd.read_file(cache)
    g["id_municipio"] = g["codarea"].astype(str)
    return g


CMAP = LinearSegmentedColormap.from_list("div", ["#c0392b", "#ec4647", "#f4a3a3", "#efefef",
                                                 "#9dc8f7", "#338ced", "#1757ac"])


def fig_mapa_regional(m, reg):
    g = malha().merge(m[["id_municipio", "regiao_imediata", "uf"]], on="id_municipio", how="left")
    g = g.dissolve(by=["regiao_imediata", "uf"]).reset_index()
    g = g.merge(reg[["regiao_imediata", "uf", "theta"]], on=["regiao_imediata", "uf"], how="left")
    norm = TwoSlopeNorm(vmin=0.4, vcenter=1.0, vmax=1.6)
    fig, ax = plt.subplots(figsize=(8.5, 9))
    g.plot(column=g.theta.clip(0.4, 1.6), cmap=CMAP, norm=norm, ax=ax, edgecolor=SURF, linewidth=0.8)
    ax.set_axis_off()
    sm = plt.cm.ScalarMappable(cmap=CMAP, norm=norm)
    cb = fig.colorbar(sm, ax=ax, orientation="horizontal", fraction=0.035, pad=0.01, aspect=35)
    cb.set_ticks([0.4, 0.7, 1.0, 1.3, 1.6], labels=["≤40%", "70%", "100%\n(o esperado)", "130%", "≥160%"])
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=13, colors=INK2, length=0)
    cb.set_label("Cobertura observada ÷ esperada, por região imediata do IBGE", color=INK2, fontsize=13)
    salva(fig, "mapa_lacuna_regional")


def fig_mapa(m):
    g = malha().merge(m[["id_municipio", "theta"]], on="id_municipio", how="left")
    cmap = CMAP
    norm = TwoSlopeNorm(vmin=0.4, vcenter=1.0, vmax=1.6)
    fig, ax = plt.subplots(figsize=(8.5, 9))
    g.plot(column=g.theta.clip(0.4, 1.6), cmap=cmap, norm=norm, ax=ax, edgecolor=SURF, linewidth=0.15)
    ax.set_axis_off()
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    cb = fig.colorbar(sm, ax=ax, orientation="horizontal", fraction=0.035, pad=0.01, aspect=35)
    cb.set_ticks([0.4, 0.7, 1.0, 1.3, 1.6], labels=["≤40%", "70%", "100%\n(o esperado)", "130%", "≥160%"])
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=13, colors=INK2, length=0)
    cb.set_label("Cobertura observada ÷ esperada (com encolhimento bayesiano)", color=INK2, fontsize=13)
    salva(fig, "mapa_lacuna")


def fig_top(m):
    d = m[m.classe == "abaixo"].nlargest(15, "lacuna_trab").iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 7))
    cor = np.where(d.alerta_polo_emprego, GRAY, BLUE)
    y = np.arange(len(d))
    ax.barh(y, d.lacuna_trab / 1000, color=cor, height=0.66, zorder=2)
    ax.set_yticks(y, [f"{n} ({u})" for n, u in zip(d.nome, d.uf)], fontsize=14)
    for yi, (v, c, e) in enumerate(zip(d.lacuna_trab, d.cobertura, d.cob_esperada)):
        ax.text(v / 1000 + 0.2, yi, f"{v/1000:.1f} mil  ·  {c*100:.0f}% vs {e*100:.0f}% esperado".replace(".", ","),
                va="center", fontsize=12.5, color=INK)
    ax.set_xlabel("Titulares de plano empresarial \"faltando\" (mil), frente ao esperado")
    ax.xaxis.grid(True, color=GRID, zorder=0)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, d.lacuna_trab.max() / 1000 * 1.75)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=BLUE, label="Lacuna provável"),
                       Patch(color=GRAY, label="Polo de emprego: parte pode ser quem mora em outra cidade")],
              loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False, fontsize=12.5)
    salva(fig, "top_municipios")


def main():
    seg = pd.read_csv(REPORTS / "segmentos_descritivos.csv")
    ef = pd.read_csv(REPORTS / "efeitos.csv")
    m = pd.read_csv(REPORTS / "municipios.csv", dtype={"id_municipio": str})
    fig_salario(seg)
    fig_efeitos(ef)
    fig_top(m)
    fig_mapa(m)
    fig_mapa_regional(m, pd.read_csv(REPORTS / "regioes.csv"))
    print(sorted(p.name for p in FIG.iterdir()))


if __name__ == "__main__":
    main()
