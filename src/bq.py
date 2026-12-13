"""Conexão com o BigQuery (Base dos Dados). Autoriza pelo navegador na 1ª vez e guarda a credencial."""
import os

import pandas_gbq
import pydata_google_auth

PROJECT = os.environ.get("GCP_PROJECT", "case-benup")
SCOPES = ["https://www.googleapis.com/auth/bigquery"]

_creds = None


def creds():
    global _creds
    if _creds is None:
        _creds = pydata_google_auth.get_user_credentials(SCOPES, use_local_webserver=True)
    return _creds


def query(sql: str):
    return pandas_gbq.read_gbq(sql, project_id=PROJECT, credentials=creds(), progress_bar_type=None)


if __name__ == "__main__":
    print(query("""
        SELECT table_name, column_name, data_type
        FROM `basedosdados.br_me_rais.INFORMATION_SCHEMA.COLUMNS`
        WHERE table_name = 'microdados_vinculos'
    """).to_string())
