# Notebooks do TCC

Os arquivos contêm código, tabelas e figuras salvas. A numeração acompanha
os experimentos de origem; saltos não indicam arquivos faltantes.
Os módulos `bct_*.py` nesta pasta são funções usadas pelos notebooks.

## Onde encontrar cada análise

| Parte do TCC | Notebook |
|---|---|
| Qualidade, cobertura e subconjuntos | [01 — Qualidade e recortes](01_qualidade_e_recortes.ipynb) |
| Ingressantes, situações, perfis e contexto curricular | [02 — Análise exploratória](02_analise_exploratoria.ipynb) |
| Comparações entre instituições e testes por perfil | [04 — Padrões e associações](04_padroes_instituicoes_e_perfis.ipynb) |
| Regressão socioeconômica, perdas e sensibilidades | [06 — Modelo ajustado da UNIFESP](06_ampliacao_e_robustez_unifesp.ipynb) |
| Composição dos evadidos e cruzamentos de perfis | [07 — Perfis e interseções](07_perfis_e_interseccoes_evasao.ipynb) |
| Contrastes de raça/cor e composição por trabalho | [08 — Contrastes e trabalho](08_contrastes_raciais_e_perfil_trabalho.ipynb) |
| Kaplan–Meier, Aalen–Johansen, cobertura e sensibilidades | [09 — Sobrevivência na UNIFESP](09_sobrevivencia_exploratoria_unifesp.ipynb) |
| Apriori e FP-Growth na UNIFESP, incluindo 2014 | [3 — Regras da UNIFESP](3_regras_associacao_unifesp.ipynb) |
| Mulheres: perfis, associações e ingresso | [18 — Mulheres no BCT](18_mulheres_bct.ipynb) |
| Classificação da evasão em quatro anos: temporal e CV | [19 — Avaliação da UNIFESP](19_avaliacao_ml_unifesp.ipynb) |
| Classificação retrospectiva, CV e importância das variáveis | [20 — Avaliação da UFRN](20_avaliacao_ml_ufrn.ipynb) |
| Apriori e FP-Growth com perfil e desempenho | [21 — Regras da UFRN](21_regras_associacao_ufrn.ipynb) |
| Comparação ampliada com Optuna, XGBoost e SVM | [22 — UNIFESP](22_optuna_xgboost_svm_unifesp.ipynb) e [23 — UFRN](23_optuna_xgboost_svm_ufrn.ipynb) |

O modelo principal da regressão é `M2_ampliado` no notebook 06. As demais
especificações são comparações de robustez, não modelos selecionados pelo menor p.
Os notebooks podem conter detalhamentos que não aparecem no texto do TCC.

## Arquivos anteriores preservados

- [1 — Conclusão em quatro anos](1_conclusao_quatro_anos_unifesp.ipynb): pergunta complementar; não corresponde à tarefa principal de evasão do TCC.
- [2 — Classificação inicial da UFRN](2_evasao_ufrn.ipynb): experimento inicial; usar 20 e 23 para as métricas da comparação atual.
- O notebook 3 permanece como referência das regras da UNIFESP; não foi duplicado.

## Leitura e execução

Para consultar os resultados, basta abrir os notebooks no GitHub. As saídas
foram preservadas das execuções locais; a publicação não refez os modelos.
Foram retirados caminhos pessoais das saídas e acrescentada uma célula de
localização do repositório. Os procedimentos estatísticos não foram alterados.

Para recalcular, é necessário fornecer as entradas privadas e seguir
[REPRODUCAO.md](../docs/REPRODUCAO.md). Os notebooks 19/20 mantêm
`EXECUTAR_CV_COMPLETA = False`: exibem a CV já executada, sem repetir a etapa
longa. A busca com Optuna, XGBoost e SVM não recebeu nova CV nem nova importância
por permutação.

UNIFESP e UFRN têm alvos diferentes: evasão em quatro anos e cancelamento
versus conclusão observados, respectivamente. As métricas não são uma
comparação direta de qualidade entre instituições.
