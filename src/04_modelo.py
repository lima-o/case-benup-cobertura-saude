"""Modelo de cobertura esperada e estimativa da lacuna por município.

Modelo principal: Poisson (erros robustos HC1) para a contagem de titulares empresariais, com exposição = vínculos
privados (offset log(vinc)). exp(coef) = razão de cobertura. A Binomial Negativa (NB2) entra para estimar a dispersão
(alpha, usada no encolhimento) e como teste de robustez. Usamos contagem e não proporção porque a cobertura
pode passar de 100% (residência x local de trabalho), o que um logit não acomoda.

Lacuna: razão observado/esperado (O/E) com encolhimento empírico-bayesiano (conjugado Gama da NB2):
    theta_i | O_i ~ Gama(O_i + 1/alpha, E_i + 1/alpha)
Em cidades pequenas, theta é puxado para 1 (sem informação suficiente para afirmar desvio).
Trabalhadores "faltando" = E_i * (1 - theta_i) quando theta_i < 1.

Saídas em reports/: efeitos.csv, municipios.csv, regioes.csv, robustez.csv, resumo.json, validacao.csv
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold

sys.path.insert(0, str(Path(__file__).parent))
from config import DATA, REPORTS  # noqa: E402

SETORES = ["agro", "industria", "construcao", "transporte", "alojamento_alim", "info_financeiro",
           "servicos_empresas", "educacao", "saude_social", "outros_servicos"]  # base: comércio
ROTULOS = {
    "ln_rem": "Salário típico (+10%)",
    "sh_grande": "Emprego em estab. 100+ (+10 p.p.)",
    "sh_micro": "Emprego em estab. <20 (+10 p.p.)",
    "sh_superior": "Trab. com ensino superior (+10 p.p.)",
    "sh_fem": "Mulheres (+10 p.p.)",
    "idade_media": "Idade média (+1 ano)",
    "ln_pop": "População (x2)",
    "ln_pib_pc": "PIB per capita (+10%)",
    "ln_vinc_hab": "Vínculos por habitante (+10%)",
    "uf_RS": "UF: RS (vs PR)", "uf_SC": "UF: SC (vs PR)",
    **{f"sh_{s}": f"Setor {s} (+10 p.p., vs comércio)" for s in SETORES},
}
ESCALA = {  # incremento usado para traduzir o coeficiente
    "ln_rem": np.log(1.1), "ln_pib_pc": np.log(1.1), "ln_vinc_hab": np.log(1.1), "ln_pop": np.log(2),
    "idade_media": 1.0, "uf_RS": 1.0, "uf_SC": 1.0,
}


def design(b: pd.DataFrame) -> pd.DataFrame:
    X = pd.DataFrame(index=b.index)
    X["ln_rem"] = np.log(b.rem_tipica)
    X["sh_grande"] = b.sh_grande
    X["sh_micro"] = b.sh_micro
    for s in SETORES:
        X[f"sh_{s}"] = b.get(f"sh_{s}", 0).fillna(0)
    X["sh_superior"] = b.sh_superior
    X["sh_fem"] = b.sh_fem
    X["idade_media"] = b.idade_media
    X["ln_pop"] = np.log(b.populacao)
    X["ln_pib_pc"] = np.log(b.pib_per_capita)
    X["ln_vinc_hab"] = np.log(b.vinc_total / b.populacao)
    X["uf_RS"] = (b.uf == "RS").astype(float)
    X["uf_SC"] = (b.uf == "SC").astype(float)
    return sm.add_constant(X)


def ajusta(y, X, exposure):
    """Modelo principal: Poisson (quase-verossimilhança) com erros robustos (HC1).
    Pondera cada município pelo seu tamanho -> o esperado fecha com o observado no total e por porte de cidade.
    Consistente para a média mesmo com sobredispersão (que vai para os erros-padrão robustos)."""
    return sm.GLM(y, X, family=sm.families.Poisson(), exposure=exposure).fit(cov_type="HC1")


def ajusta_nb(y, X, exposure):
    """Binomial Negativa (NB2): usada para estimar a heterogeneidade entre municípios (alpha) e como robustez."""
    m = sm.NegativeBinomial(y, X, exposure=exposure, loglike_method="nb2")
    r = m.fit(disp=0, maxiter=500, method="bfgs")
    return m.fit(start_params=r.params, disp=0, maxiter=200, method="newton", cov_type="HC1")


def lacuna(O, E, alpha):
    a, bb = O + 1 / alpha, E + 1 / alpha
    theta = a / bb
    lo, hi = stats.gamma.ppf(0.05, a, scale=1 / bb), stats.gamma.ppf(0.95, a, scale=1 / bb)
    return theta, lo, hi


def roda(b, y_col="tit_emp_mh", expo_col="vinc", modelo=None):
    X = design(b)
    nb = ajusta_nb(b[y_col], X, b[expo_col])
    alpha = nb.params["alpha"]
    r = nb if modelo == "nb" else ajusta(b[y_col], X, b[expo_col])
    E = r.predict(X, exposure=b[expo_col])
    theta, lo, hi = lacuna(b[y_col].values, E.values, alpha)
    return r, X, E, theta, lo, hi


def main() -> None:
    REPORTS.mkdir(exist_ok=True)
    b = pd.read_csv(DATA / "base_municipio.csv", dtype={"id_municipio": str, "id_regiao_imediata": str})
    r, X, E, theta, lo, hi = roda(b)
    alpha = ajusta_nb(b.tit_emp_mh, X, b.vinc).params["alpha"]
    print(r.summary().as_text()[:4000])
    print("alpha (NB2):", alpha, "| soma O/E:", b.tit_emp_mh.sum() / E.sum())

    # ---------- efeitos interpretáveis ----------
    rows = []
    for k in X.columns.drop("const"):
        esc = ESCALA.get(k, 0.10)
        beta, se = r.params[k], r.bse[k]
        rows.append({"variavel": k, "rotulo": ROTULOS.get(k, k), "efeito_pct": (np.exp(beta * esc) - 1) * 100,
                     "ic_lo": (np.exp((beta - 1.96 * se) * esc) - 1) * 100,
                     "ic_hi": (np.exp((beta + 1.96 * se) * esc) - 1) * 100, "p": r.pvalues[k]})
    ef = pd.DataFrame(rows).sort_values("efeito_pct")
    ef.to_csv(REPORTS / "efeitos.csv", index=False)
    print(ef.round(3).to_string())

    # ---------- municípios ----------
    b["esperado"] = E
    b["cob_esperada"] = E / b.vinc
    b["oe_bruto"] = b.tit_emp_mh / E
    b["theta"], b["theta_lo"], b["theta_hi"] = theta, lo, hi
    b["lacuna_trab"] = np.where(theta < 1, E * (1 - theta), 0)  # titulares "faltando" (EB)
    b["excesso_trab"] = np.where(theta > 1, E * (theta - 1), 0)
    b["classe"] = np.select([hi < 1, lo > 1], ["abaixo", "acima"], "dentro")
    # alerta: polos de emprego (muitos vínculos por habitante) tendem a ter lacuna artificial,
    # porque parte dos trabalhadores mora (e é contada pela ANS) em outro município
    b["alerta_polo_emprego"] = b.vinc_por_hab > b.vinc_por_hab.quantile(0.90)
    med = np.average(b.cob_esperada, weights=b.vinc)
    b["quadrante"] = np.select(
        [(b.classe == "abaixo") & (b.cob_esperada >= med), (b.classe == "abaixo") & (b.cob_esperada < med),
         (b.classe == "acima") & (b.cob_esperada >= med), (b.classe == "acima") & (b.cob_esperada < med)],
        ["abaixo_mercado_estruturado", "abaixo_mercado_fragil", "acima_mercado_estruturado", "acima_mercado_fragil"],
        "dentro_do_esperado")
    cols = ["id_municipio", "nome", "uf", "regiao_imediata", "populacao", "vinc", "vinc_total", "tit_emp_mh",
            "cobertura", "cob_esperada", "esperado", "oe_bruto", "theta", "theta_lo", "theta_hi", "lacuna_trab",
            "excesso_trab", "classe", "quadrante", "alerta_polo_emprego", "rem_tipica", "sh_grande", "sh_micro", "sh_agro",
            "sh_industria", "vinc_por_hab", "n_operadoras_emp", "share_coop"]
    b[cols].sort_values("lacuna_trab", ascending=False).to_csv(REPORTS / "municipios.csv", index=False)

    # ---------- regiões imediatas (lacuna regional x local) ----------
    g = b.groupby(["id_regiao_imediata", "regiao_imediata", "uf"]).agg(
        O=("tit_emp_mh", "sum"), E=("esperado", "sum"), vinc=("vinc", "sum"), n_mun=("nome", "size"),
        lacuna_trab=("lacuna_trab", "sum")).reset_index()
    g["theta"], g["theta_lo"], g["theta_hi"] = lacuna(g.O.values, g.E.values, alpha)
    g["cobertura"] = g.O / g.vinc
    g["cob_esperada"] = g.E / g.vinc
    # modelo próprio no nível regional (deslocamento casa-trabalho fica, em boa parte, dentro da região)
    agg_cols = ["rem_ln", "sh_grande", "sh_micro", "sh_industria", "sh_agro", "sh_fem", "idade_media", "sh_superior"]
    b["rem_ln"] = np.log(b.rem_tipica)
    reg = b.groupby("id_regiao_imediata").apply(
        lambda d: pd.Series({c: np.average(d[c].fillna(0), weights=d.vinc) for c in agg_cols}
                            | {"pib": d.pib_mil.sum(), "pop": d.populacao.sum()}),
        include_groups=False)
    g = g.merge(reg, left_on="id_regiao_imediata", right_index=True)
    Xr = pd.DataFrame({"ln_rem": g.rem_ln, "sh_grande": g.sh_grande, "sh_micro": g.sh_micro,
                       "sh_industria": g.sh_industria, "sh_agro": g.sh_agro, "sh_fem": g.sh_fem,
                       "idade_media": g.idade_media, "ln_pib_pc": np.log(g.pib * 1000 / g["pop"]),
                       "ln_pop": np.log(g["pop"]), "uf_RS": (g.uf == "RS") * 1.0, "uf_SC": (g.uf == "SC") * 1.0})
    Xr = sm.add_constant(Xr)
    rr = ajusta(g.O, Xr, g.vinc)
    alpha_r = ajusta_nb(g.O, Xr, g.vinc).params["alpha"]
    Er = rr.predict(Xr, exposure=g.vinc)
    g["E_modelo_regional"] = Er
    g["theta_modelo_regional"], g["lo_mr"], g["hi_mr"] = lacuna(g.O.values, Er.values, alpha_r)
    g["lacuna_trab_mr"] = np.where(g.theta_modelo_regional < 1, Er * (1 - g.theta_modelo_regional), 0)
    sp_reg = stats.spearmanr(g.theta, g.theta_modelo_regional).statistic
    print("REGIONAL: alpha", round(alpha_r, 3), "| ln_rem", round(rr.params["ln_rem"], 2),
          "| spearman municipal-agregado x regional:", round(sp_reg, 3))
    g.sort_values("theta").to_csv(REPORTS / "regioes.csv", index=False)

    # ---------- segmentos descritivos (robustos: agregação simples, sem modelo) ----------
    b["faixa_salario"] = pd.qcut(b.rem_tipica, 5, labels=["Q1 (menor)", "Q2", "Q3", "Q4", "Q5 (maior)"])
    b["perfil_porte"] = pd.cut(b.sh_grande, [-1, 0, 0.25, 1.01],
                               labels=["sem estab. 100+", "até 25% em estab. 100+", "mais de 25% em estab. 100+"])
    dom = b[[f"sh_{s}" for s in ["agro", "industria", "comercio", "servicos_empresas", "educacao", "saude_social",
                                 "transporte", "construcao", "alojamento_alim", "info_financeiro", "outros_servicos"]]]
    b["setor_dominante"] = dom.idxmax(axis=1).str.replace("sh_", "")
    b["porte_cidade"] = pd.cut(b.populacao, [0, 10e3, 50e3, 200e3, 1e8],
                               labels=["<10 mil", "10-50 mil", "50-200 mil", "200 mil+"])
    seg = []
    for dim in ["faixa_salario", "perfil_porte", "setor_dominante", "porte_cidade", "uf"]:
        t = b.groupby(dim, observed=True).agg(n_mun=("nome", "size"), O=("tit_emp_mh", "sum"), vinc=("vinc", "sum"),
                                              E=("esperado", "sum"), rem=("rem_tipica", "median"),
                                              lacuna_trab=("lacuna_trab", "sum")).reset_index()
        t = t.rename(columns={dim: "grupo"})
        t.insert(0, "dimensao", dim)
        seg.append(t)
    seg = pd.concat(seg)
    seg["cobertura"] = seg.O / seg.vinc
    seg["oe"] = seg.O / seg.E
    seg.to_csv(REPORTS / "segmentos_descritivos.csv", index=False)
    print(seg.round(3).to_string())
    # quanto da variação do log(O/E) é entre regiões (ICC simples, ponderado)
    lt = np.log(b.theta)
    reg_mean = lt.groupby(b.id_regiao_imediata).transform("mean")
    share_regional = float(np.var(reg_mean) / np.var(lt))

    # ---------- validação: CV 5-fold, NB vs gradient boosting ----------
    kf = KFold(5, shuffle=True, random_state=42)
    pred_nb, pred_gb = np.zeros(len(b)), np.zeros(len(b))
    Xg = X.drop(columns="const")
    for tr, te in kf.split(b):
        cv = ajusta(b.tit_emp_mh.iloc[tr], X.iloc[tr], b.vinc.iloc[tr])
        pred_nb[te] = cv.predict(X.iloc[te], exposure=b.vinc.iloc[te])
        gb = HistGradientBoostingRegressor(loss="poisson", max_iter=300, learning_rate=0.05, random_state=0)
        gb.fit(Xg.iloc[tr], b.cobertura.iloc[tr], sample_weight=b.vinc.iloc[tr])
        pred_gb[te] = gb.predict(Xg.iloc[te]) * b.vinc.iloc[te]

    def met(p):
        o = b.tit_emp_mh.values
        rr = np.corrcoef(np.log(o / b.vinc), np.log(p / b.vinc))[0, 1]
        dev = 2 * np.sum(np.where(o > 0, o * np.log(o / p), 0) - (o - p))
        dev0 = 2 * np.sum(np.where(o > 0, o * np.log(o / (b.vinc * o.sum() / b.vinc.sum())), 0))
        return {"r2_log_cobertura": rr ** 2, "deviance_explicada_poisson": 1 - dev / dev0}
    val = pd.DataFrame({"poisson_interpretavel": met(pred_nb), "gradient_boosting": met(pred_gb)})
    val.to_csv(REPORTS / "validacao.csv")
    print(val.round(3).to_string())

    # ---------- robustez ----------
    rob = {}
    base_rank = b.theta
    # R1: denominador inclui administração pública
    _, _, _, t1, _, _ = roda(b, expo_col="vinc_total")
    # R2: numerador só titulares até 64 anos
    _, _, _, t2, _, _ = roda(b, y_col="tit_emp_mh_ate64")
    # R3: sem municípios com < 1.000 vínculos (mais ruidosos)
    big = b.vinc >= 1000
    _, _, _, t3, _, _ = roda(b[big].reset_index(drop=True))
    # R4: binomial negativa (peso ~igual por município) no lugar da Poisson
    _, _, _, t4, _, _ = roda(b, modelo="nb")
    bottom = set(b.nlargest(30, "lacuna_trab").id_municipio)
    for nome, t, mask in [("denominador_com_adm_publica", t1, None), ("titulares_ate_64", t2, None),
                          ("sem_municipios_<1000_vinculos", t3, big), ("binomial_negativa", t4, None)]:
        bb = b if mask is None else b[mask].reset_index(drop=True)
        sp = stats.spearmanr(bb.theta, t).statistic
        lac = np.where(t < 1, bb.esperado * (1 - t), 0)
        top = set(bb.id_municipio.iloc[np.argsort(-lac)[:30]])
        rob[nome] = {"spearman_theta": sp, "overlap_top30_lacuna": len(top & bottom) / 30}
    rob = pd.DataFrame(rob).T
    rob.to_csv(REPORTS / "robustez.csv")
    print(rob.round(3).to_string())

    # ---------- resumo ----------
    resumo = {
        "n_municipios": int(len(b)),
        "vinc_privados": int(b.vinc.sum()), "titulares_emp": int(b.tit_emp_mh.sum()),
        "cobertura_sul": float(b.tit_emp_mh.sum() / b.vinc.sum()),
        "cobertura_mediana_municipal": float(b.cobertura.median()),
        "alpha_nb": float(alpha), "pseudo_r2_cs": float(r.pseudo_rsquared()),
        "r2_cv_log_cobertura": float(val.loc["r2_log_cobertura", "poisson_interpretavel"]),
        "deviance_cv": float(val.loc["deviance_explicada_poisson", "poisson_interpretavel"]),
        "deviance_cv_gb": float(val.loc["deviance_explicada_poisson", "gradient_boosting"]),
        "n_abaixo": int((b.classe == "abaixo").sum()), "n_acima": int((b.classe == "acima").sum()),
        "lacuna_total_trab": float(b.lacuna_trab.sum()),
        "lacuna_vinc_em_municipios_abaixo": float(b.loc[b.classe == "abaixo", "vinc"].sum()),
        "share_variacao_regional": share_regional,
        "spearman_regional_municipal_vs_modelo_regional": float(sp_reg),
        "elasticidade_salario": float(r.params["ln_rem"]),
        "elasticidade_salario_ic": [float(r.params["ln_rem"] - 1.96 * r.bse["ln_rem"]),
                                    float(r.params["ln_rem"] + 1.96 * r.bse["ln_rem"])],
        "elasticidade_salario_regional": float(rr.params["ln_rem"]),
        "cobertura_p5_p95": [float(b.cobertura.quantile(.05)), float(b.cobertura.quantile(.95))],
        "lacuna_total_sem_polos": float(b.loc[~b.alerta_polo_emprego, "lacuna_trab"].sum()),
        "quadrantes": b.quadrante.value_counts().to_dict(),
        "lacuna_por_quadrante": b.groupby("quadrante").lacuna_trab.sum().round(0).to_dict(),
    }
    (REPORTS / "resumo.json").write_text(json.dumps(resumo, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(resumo, indent=2, ensure_ascii=False))
    print(b.sort_values("lacuna_trab", ascending=False)[
        ["nome", "uf", "vinc", "cobertura", "cob_esperada", "theta", "theta_lo", "theta_hi", "lacuna_trab"]
    ].head(20).round(3).to_string())


if __name__ == "__main__":
    main()
