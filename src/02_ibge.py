"""Características municipais do IBGE para a Região Sul.

- Território (API de Localidades): nome, UF, microrregião, região geográfica imediata.
- População: Censo 2022 (SIDRA tabela 4714, variável 93).
- PIB municipal: SIDRA tabela 5938, variável 37 (PIB a preços correntes, mil R$), ano mais recente até 2023.

Saída: data/ibge_municipio.csv
"""
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
UFS = "41|42|43"  # PR, SC, RS


def sidra(url: str) -> pd.DataFrame:
    r = requests.get(url, timeout=120)
    r.raise_for_status()
    d = r.json()
    return pd.DataFrame(d[1:])  # primeira linha = cabeçalho descritivo


def main() -> None:
    loc = requests.get(
        f"https://servicodados.ibge.gov.br/api/v1/localidades/estados/{UFS}/municipios", timeout=120
    ).json()
    terr = pd.DataFrame([{
        "id_municipio": str(m["id"]),
        "nome": m["nome"],
        "uf": m["microrregiao"]["mesorregiao"]["UF"]["sigla"],
        "id_microrregiao": str(m["microrregiao"]["id"]),
        "id_regiao_imediata": str(m["regiao-imediata"]["id"]),
        "regiao_imediata": m["regiao-imediata"]["nome"],
        "id_regiao_intermediaria": str(m["regiao-imediata"]["regiao-intermediaria"]["id"]),
    } for m in loc])

    pop = sidra("https://apisidra.ibge.gov.br/values/t/4714/n6/in%20n3%2041,42,43/v/93/p/2022")
    pop = pop[["D1C", "V"]].rename(columns={"D1C": "id_municipio", "V": "populacao"})

    pib = sidra("https://apisidra.ibge.gov.br/values/t/5938/n6/in%20n3%2041,42,43/v/37/p/2021,2022,2023")
    pib = pib[["D1C", "D3C", "V"]].rename(columns={"D1C": "id_municipio", "D3C": "ano", "V": "pib_mil"})
    pib["pib_mil"] = pd.to_numeric(pib.pib_mil, errors="coerce")
    ano = pib.dropna().ano.max()
    pib = pib[pib.ano == ano].drop(columns="ano")
    print("PIB municipal — ano usado:", ano)

    out = terr.merge(pop, on="id_municipio", how="left").merge(pib, on="id_municipio", how="left")
    out["populacao"] = pd.to_numeric(out.populacao, errors="coerce")
    out["pib_per_capita"] = out.pib_mil * 1000 / out.populacao
    out["id_municipio_6"] = out.id_municipio.str[:6]
    out["ano_pib"] = ano
    out.to_csv(ROOT / "data" / "ibge_municipio.csv", index=False)
    print(out.describe().T.to_string())
    print("municípios:", len(out), "| nulos:\n", out.isna().sum().to_string())


if __name__ == "__main__":
    main()
