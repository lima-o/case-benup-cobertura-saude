"""Roda as consultas de sql/ no BigQuery (Base dos Dados) e salva os agregados em data/.

Requer um projeto Google Cloud com BigQuery (sandbox gratuito basta):
    set GCP_PROJECT=<seu-projeto>   (padrão: case-benup)
Na primeira execução abre o navegador para autorizar o acesso.
Volume processado: ~2 GB (bem dentro da cota gratuita de 1 TB/mês).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from bq import query  # noqa: E402
from config import DATA, ROOT  # noqa: E402


def main() -> None:
    DATA.mkdir(exist_ok=True)
    ans = query((ROOT / "sql" / "ans_municipio.sql").read_text(encoding="utf-8"))
    ans.to_csv(DATA / "ans_municipio.csv", index=False)
    print("ANS:", len(ans), "municípios | titulares emp. MH:", int(ans.tit_emp_mh.sum()),
          "| carga:", ans.data_carga.unique())

    rais = query((ROOT / "sql" / "rais_fino.sql").read_text(encoding="utf-8"))
    rais.to_parquet(DATA / "rais_fino.parquet", index=False)
    print("RAIS:", len(rais), "células | vínculos ativos:", int(rais.n.sum()))


if __name__ == "__main__":
    main()
