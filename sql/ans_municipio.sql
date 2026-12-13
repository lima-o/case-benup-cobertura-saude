-- Beneficiários de planos de saúde por município — Região Sul, dez/2023.
-- Fonte: Base dos Dados, basedosdados.br_ans_beneficiario.informacao_consolidada (origem: ANS PDA-024).
--
-- ATENÇÃO (qualidade de dados): a tabela acumula várias cargas da mesma competência
-- (data_carga 2024-03-01, 2024-07-02 e 2026-02-23 para 2023-12), uma delas com rótulos com
-- encoding quebrado ("Ma©dico-Hospitalar"). Somar sem filtrar conta o mesmo beneficiário 2-3x.
-- Usamos apenas a carga mais recente.
WITH base AS (
  SELECT *
  FROM `basedosdados.br_ans_beneficiario.informacao_consolidada`
  WHERE ano = 2023 AND mes = 12 AND sigla_uf IN ('PR', 'SC', 'RS')
),
ultima AS (
  SELECT * FROM base WHERE data_carga = (SELECT MAX(data_carga) FROM base)
)
SELECT
  id_municipio,
  -- numerador principal: titulares de plano coletivo empresarial médico-hospitalar
  SUM(IF(cobertura_assistencia_beneficiario = 'Medico-Hospitalar' AND contratacao_beneficiario = 'Coletivo Empresarial'
         AND tipo_vinculo = 'Titular', quantidade_beneficiario_ativo, 0)) AS tit_emp_mh,
  -- sensibilidade: titulares em idade ativa (exclui faixas 65+; padrões de faixa etária da ANS variam)
  SUM(IF(cobertura_assistencia_beneficiario = 'Medico-Hospitalar' AND contratacao_beneficiario = 'Coletivo Empresarial'
         AND tipo_vinculo = 'Titular'
         AND NOT REGEXP_CONTAINS(faixa_etaria, r'^(6[5-9]|7\d|8\d|61 ou mais)'), quantidade_beneficiario_ativo, 0)) AS tit_emp_mh_ate64,
  -- contexto: todos os beneficiários empresariais (inclui dependentes) e outros tipos de contratação
  SUM(IF(cobertura_assistencia_beneficiario = 'Medico-Hospitalar' AND contratacao_beneficiario = 'Coletivo Empresarial',
         quantidade_beneficiario_ativo, 0)) AS ben_emp_mh,
  SUM(IF(cobertura_assistencia_beneficiario = 'Medico-Hospitalar' AND contratacao_beneficiario = 'Coletivo Por Adesao'
         AND tipo_vinculo = 'Titular', quantidade_beneficiario_ativo, 0)) AS tit_adesao_mh,
  SUM(IF(cobertura_assistencia_beneficiario = 'Medico-Hospitalar' AND contratacao_beneficiario = 'Individual Ou Familiar'
         AND tipo_vinculo = 'Titular', quantidade_beneficiario_ativo, 0)) AS tit_indiv_mh,
  -- oferta: operadoras com titulares empresariais no município e peso das cooperativas médicas
  COUNT(DISTINCT IF(cobertura_assistencia_beneficiario = 'Medico-Hospitalar' AND contratacao_beneficiario = 'Coletivo Empresarial'
         AND quantidade_beneficiario_ativo > 0, codigo_operadora, NULL)) AS n_operadoras_emp,
  SUM(IF(cobertura_assistencia_beneficiario = 'Medico-Hospitalar' AND contratacao_beneficiario = 'Coletivo Empresarial'
         AND tipo_vinculo = 'Titular' AND STARTS_WITH(UPPER(modalidade_operadora), 'COOPERATIVA M'),
         quantidade_beneficiario_ativo, 0)) AS tit_emp_mh_coop,
  ANY_VALUE(CAST(data_carga AS STRING)) AS data_carga
FROM ultima
GROUP BY id_municipio
