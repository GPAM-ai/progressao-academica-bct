# Consulta e reprodução

## Resultados salvos

Os notebooks foram publicados com suas saídas anteriores. Não é necessário
executá-los para ler tabelas e figuras. A revisão para publicação validou a
estrutura e a sintaxe, preservou as imagens e não repetiu os ajustes.

Este repositório reúne a etapa analítica. Não contém os microdados nem todo o
processo de obtenção e integração das fontes. Cloná-lo, por si só, não permite
recalcular resultados individuais. Não se devem substituir as bases abaixo
por uma planilha com recorte ou codificação diferente.

## Ambiente

Na raiz do repositório, em um ambiente virtual separado com Python 3.11:

```bash
python -m pip install -r requirements.txt
python -m pip install notebook
python -m notebook notebooks
```

Instale o kernel nesse mesmo ambiente. Não execute os notebooks novos sobre
as pastas de resultados originais do TCC: o código cria tabelas, modelos e
previsões locais. Os verificadores interrompem a execução se as fontes ou
configurações congeladas forem incompatíveis; não remova essas verificações.

## Entradas privadas esperadas

Todos os caminhos são relativos à raiz do repositório:

| Análise | Entrada |
|---|---|
| 01/02/04/06/07/08 | `dados_processados/base_final/base_comparativa_v2_2014_2024.csv` |
| 09 | `dados_processados/base_final/base_comparativa_enriquecida_curriculo_2014_2024.csv` e fontes originais UNIFESP abaixo |
| 18 | `dados_processados/regras_associacao_unifesp_2014_v2/base_regras_unifesp_v2_2014_2024.csv` |
| 19/22 | `dados_processados/ml_recuperacao_2014_unifesp_15/base_ml_com_2014.csv` |
| 20/21/23 | `dados_processados/ml_evasao_ufrn_17/base_ml_ufrn_restrita.csv.gz` |

O notebook 09 reconstrói o tempo a partir de
`dados_brutos/UNIFESP/ingressantes/discentes_ingressantes_*.csv` e
`dados_brutos/UNIFESP/complementares/` (situação e informações complementares).
Também requer `fontes_documentais/sobrevivencia_09/turmas_2014.xls` até
`turmas_2024.xls` e `metadados_turmas.json`, para corroborar as datas de ingresso.
As referências documentais estão em `bct_cobertura_temporal.py`.

Os arquivos de ML são conferidos por tamanho, identificador e hash no
`outputs/protocolo_ml_20261030/manifesto_fontes.json`. Esse manifesto contém
apenas metadados, não identificadores individuais. O notebook 21 usa a mesma
base UFRN. Os três notebooks antigos mantêm suas próprias instruções de entrada.

## Sequência e duração

- 01/02: diagnóstico e descrição; 04: testes de associação; 06/08: regressões e sensibilidades; 07: cruzamentos. Os módulos executam os cálculos, e não dependem de copiar resultados do texto do TCC.
- 09 e 18: análises específicas; o notebook 18 pode levar tempo devido às 99.999 simulações por teste.
- 19/20: treino temporal. A CV completa fica desativada por padrão; os resumos e os 15 folds agregados estão incluídos. Ative a opção somente para recalcular a etapa longa. As conferências finais também consultam os resultados agregados da outra instituição, fornecidos no repositório.
- 20: a importância requer os modelos produzidos pelo próprio treino temporal; não foram enviados modelos serializados ou previsões por estudante.
- 21: mineração de regras da UFRN; escola não participa dos antecedentes.
- 22/23: novas buscas e comparação com os quatro modelos anteriores. As métricas agregadas anteriores estão incluídas; reexecutar a busca pode levar tempo. Não foi publicada uma nova CV desses modelos.

Os códigos mantêm sementes e critérios dos experimentos. Diferenças de sistema,
bibliotecas e hardware podem afetar tempos ou resultados numéricos. Os protocolos
de avaliação e de regras acompanham esta pasta.

## O que foi publicado

Código, notebooks com saídas agregadas, protocolos e tabelas agregadas de
avaliação/CV. Não foram incluídos bases individuais, listas de estudantes,
nomes, matrículas, CPFs, modelos de uso local ou previsões individuais.
`dados_brutos/`, `dados_processados/` e novas saídas são ignorados pelo Git.
Os poucos arquivos de `outputs/` versionados foram selecionados explicitamente.
Ainda assim, revise qualquer saída antes de publicar novas execuções.

O manifesto de publicação registra os hashes dos notebooks de origem e das
cópias organizadas. Não se alteraram estatísticas para preparar esta publicação.
