-- Vínculos formais ativos em 31/12/2023 — Região Sul — agregados no BigQuery.
-- Fonte: Base dos Dados, basedosdados.br_me_rais.microdados_vinculos (origem: MTE/PDET, RAIS).
-- Grão: município do estabelecimento x setor público? x divisão CNAE (2 dígitos) x porte do estabelecimento.
-- (id_municipio_trabalho é nulo em 99% dos registros de 2023; usamos id_municipio do estabelecimento.)
SELECT
  id_municipio,
  SUBSTR(natureza_juridica, 1, 1) = '1'       AS adm_publica,   -- natureza jurídica 1xxx
  SUBSTR(cnae_2, 1, 2)                        AS cnae_div,
  tamanho_estabelecimento                     AS porte,         -- 1=0 ... 10=1000+
  COUNT(*)                                    AS n,
  SUM(valor_remuneracao_dezembro)             AS rem_sum,
  SUM(IF(valor_remuneracao_dezembro > 0, LN(valor_remuneracao_dezembro), 0)) AS rem_ln_sum,
  COUNTIF(valor_remuneracao_dezembro > 0)     AS rem_ln_n,
  SUM(idade)                                  AS idade_sum,
  COUNTIF(idade < 30)                         AS jovem,
  COUNTIF(sexo = '2')                         AS fem,
  COUNTIF(SAFE_CAST(grau_instrucao_apos_2005 AS INT64) >= 9) AS superior,
  COUNTIF(indicador_simples = '1')            AS simples,
  COUNTIF(tipo_vinculo IN ('30', '31', '35')) AS estatutario
FROM `basedosdados.br_me_rais.microdados_vinculos`
WHERE ano = 2023
  AND sigla_uf IN ('PR', 'SC', 'RS')
  AND vinculo_ativo_3112 = '1'
GROUP BY 1, 2, 3, 4
