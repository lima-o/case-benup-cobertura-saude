"""Monta a base analítica: uma linha por município da Região Sul (IBGE + RAIS + ANS).

Definições
- Numerador  (tit_emp_mh): titulares de planos coletivos empresariais médico-hospitalares (ANS, dez/2023),
  pelo município de RESIDÊNCIA do beneficiário.
- Denominador (vinc): vínculos formais ativos em 31/12/2023 (RAIS), pelo município do ESTABELECIMENTO,
  excluindo administração pública (natureza jurídica 1xxx), onde predominam estatutários.
- Cobertura = tit_emp_mh / vinc.  Pode passar de 100% (residência x trabalho, aposentados com plano mantido).

Saída: data/base_municipio.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from config import DATA  # noqa: E402

SETORES = [  # (nome, divisões CNAE 2.0)
    ("agro", range(1, 4)), ("industria", range(5, 40)), ("construcao", range(41, 44)),
    ("comercio", range(45, 48)), ("transporte", range(49, 54)), ("alojamento_alim", range(55, 57)),
    ("info_financeiro", list(range(58, 64)) + list(range(64, 67))), ("servicos_empresas", range(68, 83)),
    ("adm_publica_cnae", [84]), ("educacao", [85]), ("saude_social", range(86, 89)),
    ("outros_servicos", range(90, 100)),
]
DIV2SETOR = {d: s for s, ds in SETORES for d in ds}
PORTE = {"1": "0", "2": "1-4", "3": "5-9", "4": "10-19", "5": "20-49", "6": "50-99",
         "7": "100-249", "8": "250-499", "9": "500-999", "10": "1000+"}
GRANDE = ["100-249", "250-499", "500-999", "1000+"]
MICRO = ["0", "1-4", "5-9", "10-19"]


def rais_municipio(fino: pd.DataFrame, publico: bool) -> pd.DataFrame:
    f = fino if publico else fino[~fino.adm_publica]
    s = f.groupby("id_municipio")[["n", "rem_sum", "rem_ln_sum", "rem_ln_n", "idade_sum", "jovem",
                                   "fem", "superior", "simples"]].sum()
    out = pd.DataFrame({"vinc": s.n})
    out["rem_media"] = s.rem_sum / s.n
    out["rem_tipica"] = np.exp(s.rem_ln_sum / s.rem_ln_n)  # média geométrica
    out["idade_media"] = s.idade_sum / s.n
    for c in ["jovem", "fem", "superior", "simples"]:
        out[f"sh_{c}"] = s[c] / s.n
    por = f.pivot_table(index="id_municipio", columns="porte_lbl", values="n", aggfunc="sum", fill_value=0)
    out["sh_grande"] = por.reindex(columns=GRANDE, fill_value=0).sum(1) / out.vinc
    out["sh_1000"] = por.reindex(columns=["1000+"], fill_value=0).sum(1) / out.vinc
    out["sh_micro"] = por.reindex(columns=MICRO, fill_value=0).sum(1) / out.vinc
    st = f.pivot_table(index="id_municipio", columns="setor", values="n", aggfunc="sum", fill_value=0)
    for s_ in st.columns:
        out[f"sh_{s_}"] = st[s_] / out.vinc
    return out


def main() -> None:
    fino = pd.read_parquet(DATA / "rais_fino.parquet")
    # ~198 mil vínculos sem natureza jurídica: tratados como não-públicos
    fino["adm_publica"] = fino.adm_publica.fillna(False).astype(bool)
    fino["setor"] = pd.to_numeric(fino.cnae_div, errors="coerce").map(DIV2SETOR).fillna("ignorado")
    fino["porte_lbl"] = fino.porte.map(PORTE).fillna("ign")
    fino.to_parquet(DATA / "rais_fino.parquet", index=False)

    priv = rais_municipio(fino, publico=False)
    tot = fino.groupby("id_municipio").agg(vinc_total=("n", "sum"), estatutario=("estatutario", "sum"))
    pub = fino[fino.adm_publica].groupby("id_municipio").n.sum().rename("vinc_adm_publica")

    ibge = pd.read_csv(DATA / "ibge_municipio.csv", dtype={"id_municipio": str, "id_regiao_imediata": str,
                                                          "id_regiao_intermediaria": str, "id_microrregiao": str})
    ans = pd.read_csv(DATA / "ans_municipio.csv", dtype={"id_municipio": str})

    b = (ibge.set_index("id_municipio")
         .join(priv).join(tot).join(pub)
         .join(ans.set_index("id_municipio").drop(columns="data_carga")))
    b = b.reset_index()
    for c in ["vinc", "vinc_total", "vinc_adm_publica", "tit_emp_mh", "tit_emp_mh_ate64", "ben_emp_mh",
              "tit_adesao_mh", "tit_indiv_mh", "n_operadoras_emp", "tit_emp_mh_coop"]:
        b[c] = b[c].fillna(0)
    b["cobertura"] = b.tit_emp_mh / b.vinc
    b["cobertura_total"] = b.tit_emp_mh / b.vinc_total
    b["vinc_por_hab"] = b.vinc_total / b.populacao  # >1 sugere polo de emprego; baixo sugere cidade-dormitório
    b["share_coop"] = (b.tit_emp_mh_coop / b.tit_emp_mh).where(b.tit_emp_mh > 0)
    b.to_csv(DATA / "base_municipio.csv", index=False)

    print("municípios:", len(b), "| sem RAIS:", b.vinc.eq(0).sum(), "| sem ANS:", b.tit_emp_mh.eq(0).sum())
    print("vínculos privados:", int(b.vinc.sum()), "| adm pública:", int(b.vinc_adm_publica.sum()),
          "| titulares emp.:", int(b.tit_emp_mh.sum()))
    print("cobertura agregada Sul:", round(b.tit_emp_mh.sum() / b.vinc.sum(), 4))
    uf = b.groupby("uf")[["tit_emp_mh", "vinc"]].sum()
    print((uf.tit_emp_mh / uf.vinc).round(3).to_string())
    print(b.cobertura.describe(percentiles=[.05, .25, .5, .75, .95]).round(3).to_string())
    print("cobertura > 1:", (b.cobertura > 1).sum())


if __name__ == "__main__":
    main()
