# Onde está o trabalhador formal sem plano de saúde?

Estudo estatístico com dados públicos sobre a cobertura de planos de saúde **coletivos empresariais**
nos 1.191 municípios da Região Sul (PR, SC, RS) em 2023. Case técnico de Data Scientist da Benup.

## Resultados em uma página

| | |
|---|---|
| Cobertura na Região Sul | **33,6%** dos vínculos formais privados são titulares de plano empresarial (2,75 mi ÷ 8,18 mi) |
| Variação entre cidades | de 6% (P5) a 61% (P95); mediana municipal de 21% |
| Principal fator associado | **salário típico**: +10% ↔ +27% de cobertura (IC 95%: 18% a 36%) |
| Lacuna estimada | ~190 mil titulares abaixo do esperado fora de polos de emprego (255 mil no total) |
| Onde | capitais regionais (Londrina, Pelotas, Cascavel, Santa Maria, Passo Fundo), indústria de mão de obra intensiva (Brusque, Arapongas, Rio do Sul), fronteira oeste e Campanha gaúcha |
| Acima do esperado | regiões de agroindústria (Concórdia, Videira, Joaçaba, Lajeado, Nova Prata) |
| Descartado | falta de operadoras (correlação 0,01) e troca por planos individuais ou por adesão |

## Definições

- **Numerador:** titulares de planos **coletivos empresariais médico-hospitalares** ativos em dez/2023
  (ANS, Informações Consolidadas de Beneficiários), pelo município de **residência** do beneficiário.
- **Denominador:** vínculos formais **ativos em 31/12/2023** (RAIS), pelo município do **estabelecimento**,
  **sem administração pública** (natureza jurídica 1xxx), onde predominam estatutários.
- **Fora do escopo:** dependentes, planos odontológicos, qualidade do plano e dados clínicos. Ficam como próximos passos.

## Método

1. **Cobertura esperada:** regressão de **Poisson** (quase-verossimilhança, erros robustos HC1) da contagem de
   titulares com exposição = vínculos. Covariáveis: log do salário típico (média geométrica), participação de setores (base:
   comércio) e de estabelecimentos pequenos e grandes, % mulheres, % com ensino superior, idade média, log da população, log do PIB per capita,
   log de vínculos por habitante (controle de residência × trabalho) e UF. A Poisson pondera pelo tamanho
   do município, e o esperado fecha com o observado no total e por porte de cidade.
2. **Lacuna:** razão observado/esperado com **encolhimento empírico-bayesiano** (Gama-Poisson; dispersão
   estimada por uma binomial negativa NB2). Cidades pequenas são puxadas para o esperado.
   Titulares "faltando" = E × (1 − θ) quando θ < 1.
3. **Agregação regional:** 96 regiões imediatas do IBGE, com a soma de O e E e um modelo próprio no nível regional.
4. **Validação:** validação cruzada em 5 partes contra um gradient boosting (Poisson). O modelo interpretável
   teve deviance explicada de 0,53 e o gradient boosting, de 0,44.
5. **Robustez:** denominador com setor público, titulares até 64 anos, sem cidades com menos de 1.000 vínculos, binomial negativa
   e modelo regional. As correlações de Spearman do ranking ficaram entre 0,78 e 0,995 (`reports/robustez.csv`).

## Qualidade dos dados: o que checamos

- **A tabela da ANS na Base dos Dados acumula várias cargas da mesma competência.** Dez/2023 aparece com
  `data_carga` 2024-03, 2024-07 (com encoding quebrado) e 2026-02. Somar sem filtrar conta cada beneficiário de 2 a 3 vezes.
  Usamos só a **última carga**. A conferência contra o arquivo oficial da ANS deu diferença total de **0,009%** e correlação
  municipal de 0,99999 (`src/qa_ans_oficial.py`, `reports/qa_ans_vs_oficial.csv`).
- **Residência × trabalho:** 15 municípios têm cobertura acima de 100%. Tratamos com controle de vínculos por habitante,
  alerta de "polo de emprego" (decil superior de vínculos/hab.) e análise regional.
- `id_municipio_trabalho` vem vazio em 99% dos vínculos da RAIS 2023, por isso usamos o município do estabelecimento.
- 198 mil vínculos estão sem natureza jurídica e foram tratados como privados. O total fecha com a RAIS (9.584.904 vínculos ativos).
- **A cobertura por segmento (setor × porte) não é identificável com dados agregados.** A tentativa ecológica
  (`src/06_segmentos_ecologico.py`) dá estimativas instáveis e implausíveis, e o achado vai para as limitações.

## Como rodar

```bash
python -m venv .venv && .venv/Scripts/activate      # Windows (Linux/Mac: source .venv/bin/activate)
pip install -r requirements.txt

set GCP_PROJECT=<seu-projeto-google-cloud>          # BigQuery sandbox gratuito basta (~2 GB processados)
python src/01_extrair.py      # consultas em sql/ -> data/ans_municipio.csv, data/rais_fino.parquet
python src/02_ibge.py         # população (Censo 2022), PIB 2023 e territórios -> data/ibge_municipio.csv
python src/03_base.py         # base analítica -> data/base_municipio.csv
python src/04_modelo.py       # modelo, lacuna, regiões, segmentos, validação e robustez -> reports/
python src/05_figuras.py      # figuras -> reports/figuras/
python src/06_segmentos_ecologico.py   # tentativa de estimativa por segmento (limitação)
python src/qa_ans_oficial.py  # opcional: confere com os CSVs oficiais da ANS (baixar para RAW_DIR/ans/)
```

A primeira consulta abre o navegador para autorizar o acesso ao BigQuery. Os dados agregados já estão
versionados em `data/`, então os passos 3 a 6 rodam sem BigQuery.

## Estrutura

```
sql/       consultas BigQuery (Base dos Dados): RAIS e ANS
src/       extração, base, modelo, figuras e checagens
data/      dados agregados por município (versionados)
reports/   resultados: municipios.csv, regioes.csv, efeitos.csv, robustez.csv, validacao.csv,
           segmentos_descritivos.csv, resumo.json, figuras/
```

## Limitações

- **Associação, não causa.** Os coeficientes descrevem diferenças entre cidades.
- **Residência × trabalho.** A ANS e a RAIS contam em municípios diferentes, e os polos de emprego exigem cautela.
- **Inferência ecológica.** Não dá para dizer quais segmentos, dentro de uma cidade, estão descobertos.
- O perfil econômico explica cerca de 20% da variação de cobertura entre cidades (R² em log, fora da amostra). O restante é local.
- Ano único (2023). Sem dependentes nem qualidade do plano.

## Uso de IA generativa

O autor (Victor Lima) definiu a pergunta de negócio, o foco no RH de grandes empresas (clientes da Benup), o escopo
(sem dependentes e sem dados clínicos) e revisou cada escolha de método. O **Claude (Anthropic)** escreveu o código, as
consultas SQL e a primeira versão dos slides, e propôs métodos que foram discutidos e ajustados.

## Fontes

- RAIS Vínculos 2023, MTE/PDET, via Base dos Dados (`basedosdados.br_me_rais.microdados_vinculos`).
- ANS, Informações Consolidadas de Beneficiários (PDA-024), dez/2023, via Base dos Dados
  (`basedosdados.br_ans_beneficiario.informacao_consolidada`) e conferida com dadosabertos.ans.gov.br.
- IBGE: API de Localidades, SIDRA 4714 (Censo 2022), SIDRA 5938 (PIB dos Municípios 2023) e API de Malhas.
