"""Checagem de qualidade: compara o numerador extraído da Base dos Dados com o arquivo oficial da ANS.

Arquivos oficiais (baixar manualmente para RAW_DIR/ans/):
https://dadosabertos.ans.gov.br/FTP/PDA/informacoes_consolidadas_de_beneficiarios-024/202312/
  pda-024-icb-PR-2023_12.zip, pda-024-icb-SC-2023_12.zip, pda-024-icb-RS-2023_12.zip
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from config import DATA, RAW, REPORTS  # noqa: E402

COLS = ["CD_MUNICIPIO", "DE_CONTRATACAO_PLANO", "COBERTURA_ASSIST_PLAN", "TIPO_VINCULO", "QT_BENEFICIARIO_ATIVO"]


def main() -> None:
    frames = [pd.read_csv(f, sep=";", usecols=COLS, dtype=str, encoding="utf-8")
              for f in sorted((RAW / "ans").glob("pda-024-icb-*-2023_12.csv"))]
    of = pd.concat(frames)
    of["QT_BENEFICIARIO_ATIVO"] = pd.to_numeric(of.QT_BENEFICIARIO_ATIVO)
    of = of[(of.COBERTURA_ASSIST_PLAN == "Médico-hospitalar") & (of.DE_CONTRATACAO_PLANO == "Coletivo Empresarial")
            & (of.TIPO_VINCULO == "Titular")]
    of = of.groupby("CD_MUNICIPIO").QT_BENEFICIARIO_ATIVO.sum().rename("oficial")

    bd = pd.read_csv(DATA / "ans_municipio.csv", dtype={"id_municipio": str})
    bd["CD_MUNICIPIO"] = bd.id_municipio.str[:6]
    cmp_ = bd.set_index("CD_MUNICIPIO")[["tit_emp_mh"]].join(of, how="outer").fillna(0)
    cmp_["dif"] = cmp_.tit_emp_mh - cmp_.oficial
    cmp_["dif_pct"] = cmp_.dif / cmp_.oficial.where(cmp_.oficial > 0)
    REPORTS.mkdir(exist_ok=True)
    resumo = pd.Series({
        "titulares_base_dos_dados": cmp_.tit_emp_mh.sum(),
        "titulares_arquivo_oficial": cmp_.oficial.sum(),
        "diferenca_total_pct": cmp_.dif.sum() / cmp_.oficial.sum() * 100,
        "municipios_com_dif_acima_1pct": int((cmp_.dif_pct.abs() > 0.01).sum()),
        "correlacao_municipal": cmp_.tit_emp_mh.corr(cmp_.oficial),
    })
    resumo.to_csv(REPORTS / "qa_ans_vs_oficial.csv", header=["valor"])
    print(resumo.to_string())


if __name__ == "__main__":
    main()
