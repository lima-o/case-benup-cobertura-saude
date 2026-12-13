"""Tentativa (documentada) de estimar cobertura por SEGMENTO (setor x porte) com dados agregados.

Ideia: titulares_m = soma_k vinculos_mk * p_k, com p_k >= 0 a cobertura do segmento k, estimada por
mínimos quadrados não negativos entre municípios (e entre regiões imediatas), com bootstrap.

Resultado: estimativas instáveis e implausíveis (zeros, valores acima de 100%, intervalos enormes).
É o problema clássico de inferência ecológica: com totais por cidade não se identifica o comportamento
de cada segmento dentro da cidade. Conclusão usada na apresentação: cobertura por segmento exige dado
por empresa/colaborador (ex.: dados da Benup). Saída: reports/segmentos_ecologico.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import nnls

sys.path.insert(0, str(Path(__file__).parent))
from config import DATA, REPORTS  # noqa: E402

GRUPO = {"agro": "agro", "industria": "industria", "construcao": "construcao", "comercio": "comercio",
         "transporte": "servicos", "alojamento_alim": "servicos", "servicos_empresas": "servicos",
         "outros_servicos": "servicos", "info_financeiro": "financeiro_info", "educacao": "educ_saude",
         "saude_social": "educ_saude", "adm_publica_cnae": "servicos", "ignorado": "servicos"}


def main() -> None:
    b = pd.read_csv(DATA / "base_municipio.csv", dtype={"id_municipio": str, "id_regiao_imediata": str})
    f = pd.read_parquet(DATA / "rais_fino.parquet")
    f = f[~f.adm_publica.fillna(False).astype(bool)].copy()
    f["sg"] = f.setor.map(GRUPO)
    f["pg"] = np.select([f.porte_lbl.isin(["0", "1-4", "5-9", "10-19"]), f.porte_lbl.isin(["20-49", "50-99"])],
                        ["<20", "20-99"], "100+")
    f["cell"] = f.sg + " | " + f.pg
    f = f.merge(b[["id_municipio", "id_regiao_imediata"]], on="id_municipio")
    out = []
    for nivel in ["id_municipio", "id_regiao_imediata"]:
        M = f.pivot_table(index=nivel, columns="cell", values="n", aggfunc="sum", fill_value=0)
        y = b.groupby(nivel).tit_emp_mh.sum().reindex(M.index).values
        w = 1 / np.sqrt(y + 10)
        p, _ = nnls(M.values * w[:, None], y * w)
        rng = np.random.default_rng(0)
        bt = []
        for _ in range(200):
            i = rng.integers(0, len(y), len(y))
            bt.append(nnls(M.values[i] * w[i, None], y[i] * w[i])[0])
        bt = np.array(bt)
        out.append(pd.DataFrame({"nivel": nivel, "segmento": M.columns, "cobertura_estimada": p,
                                 "ic90_lo": np.percentile(bt, 5, 0), "ic90_hi": np.percentile(bt, 95, 0),
                                 "vinculos": M.sum().values}))
    out = pd.concat(out)
    out.to_csv(REPORTS / "segmentos_ecologico.csv", index=False)
    print(out.round(3).to_string())


if __name__ == "__main__":
    main()
