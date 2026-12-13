"""Análise exploratória orientada ao RH: tabelas e figuras usadas na apresentação.

Perguntas:
  A. Onde está, em número de pessoas, o trabalhador formal sem plano empresarial?
  B. O salário explica a cobertura? E quanto sobra sem explicação?
  C. Cidades onde um grande empregador do mesmo setor domina: a cobertura depende do setor ou da decisão da empresa?
  D. Onde a cobertura fica abaixo do esperado (régua do modelo) e quantas pessoas faltam?
  E. Para o RH: em cada mercado de trabalho (região imediata), plano é norma ou diferencial?

Entrada: data/rais_fino.parquet, data/base_municipio.csv, reports/municipios.csv, reports/regioes.csv
Saída:   reports/exploratoria/*.csv e reports/figuras/e*.png
"""
import json
import sys
from pathlib import Path

import geopandas as gpd
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

sys.path.insert(0, str(Path(__file__).parent))
from config import DATA, REPORTS  # noqa: E402

OUT = REPORTS / "exploratoria"
OUT.mkdir(parents=True, exist_ok=True)
FIG = REPORTS / "figuras"
FIG.mkdir(parents=True, exist_ok=True)

INK, INK2, GRID, BASE, SURF = "#14231A", "#55605A", "#E3E6DE", "#C5CABF", "#F7F8F3"
ABAIXO, ACIMA, NEUTRO, FOCO = "#D9622B", "#2F6FB5", "#B7BCB4", "#2C6E0B"
mpl.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 15, "axes.edgecolor": BASE,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
    "axes.spines.right": False, "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
})


def br(x, casas=0):
    return f"{x:,.{casas}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def salva(fig, nome):
    fig.savefig(FIG / f"{nome}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def carrega():
    r = pd.read_parquet(DATA / "rais_fino.parquet")
    b = pd.read_csv(DATA / "base_municipio.csv", dtype={"id_municipio": str})
    m = pd.read_csv(REPORTS / "municipios.csv", dtype={"id_municipio": str})
    reg = pd.read_csv(REPORTS / "regioes.csv")
    p = r[~r.adm_publica.astype(bool)].copy()
    p["porte"] = p.porte.astype(int)
    p["grande"] = p.porte == 10  # estabelecimento com 1.000+ vínculos
    v1000 = p[p.grande].groupby("id_municipio").n.sum().rename("v1000")
    m = m.merge(v1000, on="id_municipio", how="left").fillna({"v1000": 0})
    m = m.merge(b[["id_municipio", "id_regiao_imediata"]], on="id_municipio")
    m["sem_plano"] = (m.vinc - m.tit_emp_mh).clip(lower=0)
    m["lacuna_conservadora"] = np.where(m.alerta_polo_emprego, 0, m.lacuna_trab)
    m["faixa_pop"] = pd.cut(m.populacao, [0, 10e3, 50e3, 200e3, 1e9],
                            labels=["Até 10 mil hab.", "10 a 50 mil", "50 a 200 mil", "Mais de 200 mil"])
    rv = m.groupby("id_regiao_imediata").v1000.sum()
    reg = reg.merge(rv, on="id_regiao_imediata")
    return p, m, reg


# ---------- A. volume ----------
def volume(m):
    t = m.groupby("faixa_pop", observed=True).agg(
        municipios=("nome", "size"), vinc=("vinc", "sum"), titulares=("tit_emp_mh", "sum"),
        sem_plano=("sem_plano", "sum"), lacuna=("lacuna_conservadora", "sum"), v1000=("v1000", "sum"))
    t["cobertura"] = t.titulares / t.vinc
    t["pct_sem_plano"] = t.sem_plano / t.sem_plano.sum()
    t["pct_lacuna"] = t.lacuna / t.lacuna.sum()
    t.to_csv(OUT / "volume_por_porte_cidade.csv")
    s = m.sort_values("sem_plano", ascending=False)
    top = s[["nome", "uf", "vinc", "tit_emp_mh", "sem_plano", "cobertura", "cob_esperada"]].head(20)
    top.to_csv(OUT / "top20_sem_plano.csv", index=False)
    conc = {k: float(s.sem_plano.head(k).sum() / s.sem_plano.sum()) for k in (5, 10, 26, 50)}

    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    y = np.arange(len(t))[::-1]
    h = 0.36
    ax.barh(y + h / 2, t.pct_sem_plano * 100, height=h - 0.04, color=NEUTRO, zorder=2)
    ax.barh(y - h / 2, t.pct_lacuna * 100, height=h - 0.04, color=ABAIXO, zorder=2)
    for yi, a, l in zip(y, t.pct_sem_plano, t.pct_lacuna):
        ax.text(a * 100 + 0.8, yi + h / 2, f"{a*100:.0f}%", va="center", fontsize=14, color=INK)
        ax.text(l * 100 + 0.8, yi - h / 2, f"{l*100:.0f}%", va="center", fontsize=14, color=INK, fontweight="bold")
    ax.set_yticks(y, t.index, fontsize=14)
    ax.set_xlim(0, 50)
    ax.set_xticks([])
    ax.spines[["left", "bottom"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(handles=[Patch(color=NEUTRO, label="Todos os trabalhadores sem plano (5,4 mi)"),
                       Patch(color=ABAIXO, label="Os que faltam frente ao esperado (190 mil)")],
              loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False, fontsize=13)
    salva(fig, "e1_volume_vs_lacuna")
    return t, conc


# ---------- B. salário ----------
def salario(m):
    d = m[m.vinc >= 1000].copy()
    d["sal_mil"] = d.rem_tipica / 1000
    faixa = d[(d.sal_mil >= 2.3) & (d.sal_mil <= 2.7)]
    q = faixa.cobertura.quantile([.1, .5, .9])
    # quintis ponderados (todas as cidades), para o texto
    m2 = m.copy()
    m2["q"] = pd.qcut(m2.rem_tipica, 5, labels=False)
    qt = m2.groupby("q").agg(tit=("tit_emp_mh", "sum"), vinc=("vinc", "sum"), sal=("rem_tipica", "median"))
    qt["cob"] = qt.tit / qt.vinc
    qt.to_csv(OUT / "cobertura_por_quintil_salario.csv")

    fig, ax = plt.subplots(figsize=(9.5, 5.6))
    ax.axvspan(2.3, 2.7, color="#ECEFE6", zorder=0)
    ax.scatter(d.sal_mil, (d.cobertura * 100).clip(upper=90), s=np.sqrt(d.vinc) / 4, color=NEUTRO,
               alpha=0.75, edgecolor=SURF, linewidth=0.6, zorder=2)
    bins = np.arange(1.9, 4.6, 0.25)
    d["bin"] = pd.cut(d.sal_mil, bins)
    med = d.groupby("bin", observed=True).agg(x=("sal_mil", "median"), tit=("tit_emp_mh", "sum"), v=("vinc", "sum"), n=("nome", "size"))
    med = med[med.n >= 15]
    ax.plot(med.x, med.tit / med.v * 100, color=INK, lw=2.5, zorder=3)
    ax.text(med.x.iloc[-1] + 0.05, (med.tit / med.v * 100).iloc[-1], "média das\ncidades", fontsize=12.5,
            color=INK, va="center")
    ax.annotate(f"Mesma faixa de salário:\nde {q[.1]*100:.0f}% a {q[.9]*100:.0f}% de cobertura",
                xy=(2.5, 72), ha="center", fontsize=13.5, color=INK, fontweight="bold")
    ax.set_xlim(1.9, 4.0)
    ax.xaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f"{v:.2f}".replace(".", ",")))
    ax.set_ylim(0, 90)
    ax.set_xlabel("Salário típico da cidade (R$ mil por mês)")
    ax.set_ylabel("Trabalhadores com plano empresarial (%)")
    ax.yaxis.grid(True, color=GRID, zorder=0)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    salva(fig, "e2_salario_dispersao")
    return qt, q


# ---------- C. cidades de um grande empregador ----------
def frigorificos(p, m):
    big = p[p.grande]
    dom = (big.groupby(["id_municipio", "cnae_div"]).n.sum().reset_index()
           .sort_values("n").groupby("id_municipio").tail(1).rename(columns={"cnae_div": "div", "n": "n_div"}))
    d = m.merge(dom, on="id_municipio")
    d["sh_div"] = d.n_div / d.vinc
    f = d[(d["div"] == "10") & (d.sh_div >= 0.20)].copy()
    f[["nome", "uf", "regiao_imediata", "vinc", "sh_div", "rem_tipica", "cobertura", "cob_esperada"]] \
        .sort_values("cobertura").to_csv(OUT / "cidades_industria_alimentos.csv", index=False)
    res = {"n": int(len(f)), "vinc": int(f.vinc.sum()), "cob_min": float(f.cobertura.min()),
           "cob_max": float(f.cobertura.max()), "cob_p10": float(f.cobertura.quantile(.1)),
           "cob_p90": float(f.cobertura.quantile(.9)), "cob_mediana": float(f.cobertura.median()),
           "sal_min": float(f.rem_tipica.min()), "sal_max": float(f.rem_tipica.max()),
           "sh_div_mediana": float(f.sh_div.median()),
           "baixo_15": int((f.cobertura < 0.15).sum()), "alto_35": int((f.cobertura >= 0.35).sum())}

    fig, ax = plt.subplots(figsize=(10, 3.9))
    ordem = ["PR", "SC", "RS"]
    rng = np.random.default_rng(7)
    for i, uf in enumerate(ordem):
        g = f[f.uf == uf]
        yy = (2 - i) + rng.uniform(-0.18, 0.18, len(g))
        ax.scatter(g.cobertura * 100, yy, s=np.sqrt(g.vinc) * 2.2, color=FOCO, alpha=0.85,
                   edgecolor=SURF, linewidth=1.2, zorder=3)
    ax.axvline(33.6, color=INK2, lw=1.2, ls=(0, (3, 3)), zorder=1)
    ax.text(34.4, 2.55, "média do Sul: 34%", ha="left", fontsize=12.5, color=INK2)
    ax.set_yticks([2, 1, 0], ordem, fontsize=14)
    ax.set_ylim(-0.6, 2.75)
    ax.set_xlim(0, 70)
    ax.set_xticks(range(0, 71, 10), [f"{v}%" for v in range(0, 71, 10)])
    ax.set_xlabel("Trabalhadores com plano empresarial na cidade (cada ponto é uma cidade; tamanho = nº de empregos)")
    ax.xaxis.grid(True, color=GRID, zorder=0)
    ax.spines[["left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    salva(fig, "e3_cidades_frigorifico")
    return res


# ---------- D. régua: real x esperado ----------
def regua(m):
    d = m[(m.classe == "abaixo") & (~m.alerta_polo_emprego)].nlargest(10, "lacuna_trab").iloc[::-1]
    d[["nome", "uf", "vinc", "cobertura", "cob_esperada", "lacuna_trab"]].to_csv(OUT / "top10_lacuna.csv", index=False)
    fig, ax = plt.subplots(figsize=(8, 5.6))
    y = np.arange(len(d))
    ax.hlines(y, d.cobertura * 100, d.cob_esperada * 100, color=BASE, lw=4, zorder=1)
    ax.scatter(d.cob_esperada * 100, y, s=150, color=SURF, edgecolor=INK, linewidth=2.2, zorder=3)
    ax.scatter(d.cobertura * 100, y, s=150, color=ABAIXO, edgecolor=SURF, linewidth=1.5, zorder=3)
    for yi, (e, lac) in enumerate(zip(d.cob_esperada, d.lacuna_trab)):
        ax.text(e * 100 + 2.5, yi, f"−{br(lac/1000, 1)} mil", va="center", fontsize=16, color=INK, fontweight="bold")
    ax.set_yticks(y, [f"{n} ({u})" for n, u in zip(d.nome, d.uf)], fontsize=16)
    ax.set_xlim(0, 86)
    ax.set_xticks(range(0, 71, 20), [f"{v}%" for v in range(0, 71, 20)], fontsize=15)
    ax.xaxis.grid(True, color=GRID, zorder=0)
    ax.spines[["left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=ABAIXO, markersize=12, label="Real"),
                       Line2D([], [], marker="o", ls="", markerfacecolor=SURF, markeredgecolor=INK, markeredgewidth=2,
                              markersize=12, label="Esperada (régua)"),
                       Line2D([], [], ls="", label="−N mil = pessoas a menos com plano")],
              loc="lower left", bbox_to_anchor=(-0.32, 1.0), ncol=3, frameon=False, fontsize=15, handletextpad=0.3,
              columnspacing=1.2)
    salva(fig, "e4_regua_top10")
    return d


# ---------- E. mercados de trabalho (região imediata) ----------
def classe_regiao(theta):
    return np.where(theta < 0.9, "abaixo", np.where(theta > 1.1, "acima", "no esperado"))


def mercados(reg):
    reg = reg.copy()
    reg["situacao"] = classe_regiao(reg.theta)
    reg["norma"] = np.where(reg.cobertura >= 0.33, "plano é norma",
                            np.where(reg.cobertura < 0.22, "plano é raro", "intermediário"))
    cols = ["regiao_imediata", "uf", "vinc", "v1000", "cobertura", "cob_esperada", "theta", "situacao", "norma", "lacuna_trab"]
    reg[cols].sort_values("v1000", ascending=False).to_csv(OUT / "mercados_regionais.csv", index=False)

    # as 15 regiões com mais empregos em estabelecimentos de 1.000+ (o público típico da Benup)
    d = reg.nlargest(15, "v1000").iloc[::-1]
    cor = {"abaixo": ABAIXO, "acima": ACIMA, "no esperado": INK2}
    d = d.assign(nome=d.regiao_imediata.replace({"Novo Hamburgo - São Leopoldo": "N. Hamburgo"}))
    fig, ax = plt.subplots(figsize=(8, 7))
    y = np.arange(len(d))
    ax.hlines(y, d.cobertura * 100, d.cob_esperada * 100, color=BASE, lw=4, zorder=1)
    ax.scatter(d.cob_esperada * 100, y, s=130, color=SURF, edgecolor=INK, linewidth=2.2, zorder=3)
    ax.scatter(d.cobertura * 100, y, s=130, color=d.situacao.map(cor), edgecolor=SURF, linewidth=1.5, zorder=4)
    for yi, (c, e, s) in enumerate(zip(d.cobertura, d.cob_esperada, d.situacao)):
        ax.text(max(c, e) * 100 + 2.5, yi, f"{c*100:.0f}%", va="center", fontsize=16,
                color=INK, fontweight="bold" if s != "no esperado" else "normal")
    ax.set_yticks(y, [f"{n} · {br(v/1000)} mil" for n, v in zip(d.nome, d.v1000)], fontsize=16)
    ax.set_xlim(10, 62)
    ax.set_xticks(range(10, 61, 10), [f"{v}%" for v in range(10, 61, 10)], fontsize=15)
    ax.xaxis.grid(True, color=GRID, zorder=0)
    ax.spines[["left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=ABAIXO, markersize=12, label="Real, abaixo do esperado"),
                       Line2D([], [], marker="o", ls="", color=ACIMA, markersize=12, label="Real, acima do esperado"),
                       Line2D([], [], marker="o", ls="", color=INK2, markersize=12, label="Real, no esperado"),
                       Line2D([], [], marker="o", ls="", markerfacecolor=SURF, markeredgecolor=INK, markeredgewidth=2,
                              markersize=12, label="Esperado")],
              loc="lower left", bbox_to_anchor=(-0.45, 1.0), ncol=2, frameon=False, fontsize=15, handletextpad=0.3)
    salva(fig, "e6_mercados")
    return reg


def mapa(m, reg):
    g = gpd.read_file(DATA / "malha_sul.geojson")
    g["id_municipio"] = g["codarea"].astype(str)
    g = g.merge(m[["id_municipio", "id_regiao_imediata"]], on="id_municipio", how="left")
    g = g.dissolve(by="id_regiao_imediata").reset_index()
    g = g.merge(reg[["id_regiao_imediata", "regiao_imediata", "situacao"]], on="id_regiao_imediata", how="left")
    cor = {"abaixo": ABAIXO, "acima": ACIMA, "no esperado": "#DADDD5"}
    fig, ax = plt.subplots(figsize=(8, 8.6))
    g.plot(color=g.situacao.map(cor), ax=ax, edgecolor=SURF, linewidth=0.9)
    rot = {"Rio do Sul": (0.25, 0), "Santa Maria": (0, 0), "Passo Fundo": (0, 0), "Cascavel": (0, 0),
           "Londrina": (0.45, 0.05), "Pelotas": (0, 0), "Concórdia": (-0.1, 0), "Maringá": (-0.8, 0.2),
           "Caxias do Sul": (0, 0)}
    gp = g.to_crs(5880)
    for i, rw in g[g.regiao_imediata.isin(rot)].iterrows():
        c = gp.loc[i].geometry.representative_point()
        c = gpd.GeoSeries([c], crs=5880).to_crs(g.crs).iloc[0]
        dx, dy = rot[rw.regiao_imediata]
        ax.text(c.x + dx, c.y + dy, rw.regiao_imediata, fontsize=13, ha="center", va="center", color=INK, fontweight="bold",
                path_effects=[mpl.patheffects.withStroke(linewidth=3, foreground="white")])
    ax.set_axis_off()
    ax.legend(handles=[Patch(color=ABAIXO, label="Abaixo do esperado"), Patch(color="#DADDD5", label="No esperado"),
                       Patch(color=ACIMA, label="Acima do esperado")],
              loc="center left", bbox_to_anchor=(0.80, 0.30), ncol=1, frameon=False, fontsize=15)
    salva(fig, "e5_mapa_regioes")


def main():
    import matplotlib.patheffects  # noqa: F401
    p, m, reg = carrega()
    t, conc = volume(m)
    qt, qfaixa = salario(m)
    fr = frigorificos(p, m)
    top = regua(m)
    reg = mercados(reg)
    mapa(m, reg)
    resumo = {
        "vinc": int(m.vinc.sum()), "titulares": int(m.tit_emp_mh.sum()), "sem_plano": int(m.sem_plano.sum()),
        "lacuna_total": float(m.lacuna_trab.sum()), "lacuna_conservadora": float(m.lacuna_conservadora.sum()),
        "concentracao_sem_plano_topN": conc,
        "volume_por_porte_cidade": t.reset_index().to_dict("records"),
        "faixa_salario_2300_2700_p10_p50_p90": qfaixa.tolist(),
        "quintis_salario": qt.reset_index().to_dict("records"),
        "cidades_industria_alimentos": fr,
        "v1000_total": int(m.v1000.sum()), "v500_info": "estab. 1000+ = porte 10 da RAIS",
        "v1000_em_cidades_abaixo": int(m.loc[m.classe == "abaixo", "v1000"].sum()),
        "regioes_situacao": reg.situacao.value_counts().to_dict(),
        "regioes_norma": reg.norma.value_counts().to_dict(),
    }
    (OUT / "resumo_exploratoria.json").write_text(json.dumps(resumo, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(json.dumps(resumo, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
