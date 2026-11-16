# Protocolo de avaliacao dos modelos de evasao

Versao 1, 30/10/2026. Etapa atual: protocolo e auditoria das particoes; nenhum modelo novo executado.
Este documento orienta a proxima rodada. Nao substitui retroativamente os protocolos dos resultados anteriores.

## 1. Perguntas e amostras

| Instituicao | Pergunta | Base preservada | N |
|---|---|---|---:|
| UNIFESP | Evasao registrada em ate quatro anos da referencia de ingresso? | `dados_processados/ml_recuperacao_2014_unifesp_15/base_ml_com_2014.csv` | 1668 |
| UFRN | Cancelamento ou conclusao observados entre vinculos com desfecho terminal? | `dados_processados/ml_evasao_ufrn_17/base_ml_ufrn_restrita.csv.gz` | 6685 |

Classe positiva = 1 (evasao/cancelamento). Na UNIFESP, 0 significa ausencia de evasao no horizonte, nao necessariamente conclusao. Na UFRN, 0 significa conclusao/formatura; ativos nao entram. Preservar rotulos, exclusoes e variaveis existentes, sem incorporar novos alunos nesta rodada.

As tarefas nao sao equivalentes. Na UFRN, a falta de datas de cancelamento impede assegurar que o desempenho do primeiro semestre antecedeu a saida. Na UNIFESP, a temporalidade de parte dos questionarios nao e comprovada. Sao estudos retrospectivos; separar coortes nao simula, por si so, a disponibilidade historica dos rotulos.

## 2. Experimento principal: divisao temporal

| Instituicao | Treino do classificador | Validacao | Teste |
|---|---|---|---|
| UNIFESP | 2014-2018: 1064 (63,8%) | 2019: 244 (14,6%) | 2020-2021: 360 (21,6%) |
| UFRN | 2014-2017: 4464 (66,8%) | 2018: 1126 (16,8%) | 2019: 1095 (16,4%) |

Na UFRN, 2017 deixa de ser reservado exclusivamente para calibracao e passa a integrar o treino. Antes, o classificador era treinado em 3331 vinculos (49,8%). Na UNIFESP, nao se muda a composicao das tres particoes principais.

70/10/20 e uma referencia de alocacao, nao uma exigencia estatistica. Priorizar anos completos e numero suficiente de casos nas duas classes. Nao transferir alunos entre anos para obter percentuais exatos. O teste UNIFESP continua com dois anos para preservar os mesmos 360 casos, em vez de trocar o teste depois de conhecer seus resultados.

A coluna `particao` nas bases originais continua descrevendo o experimento antigo. O novo experimento deve derivar suas particoes do ano segundo esta tabela, sem sobrescrever a base original.

## 3. Selecao, calibracao e limiar

1. Fixar e salvar grades pequenas dos quatro modelos antes de treina-los: Random Forest, Naive Bayes categorico, regressao logistica L2 e MLP. A etapa seguinte implementara as grades; nao ampliar a busca apos consultar o teste.
2. Escolher hiperparametros pelo menor Brier medio em validacoes internas temporais do treino. UFRN: validar separadamente 2015, 2016 e 2017, sempre treinando de 2014 ate o ano anterior. UNIFESP: validar 2016, 2017 e 2018 com a mesma regra. Media com peso igual por coorte; desempate pela ordem previamente salva da grade. Brier privilegia a qualidade das probabilidades, enquanto F1 avaliara a decisao binaria.
3. Reajustar cada classificador escolhido em todo o seu treino. O modelo principal usa probabilidades sem recalibracao adicional. Preservar uma analise secundaria com sigmoide: ajustar o calibrador nas previsoes fora do treino dos anos internos acima, usando a configuracao escolhida. Nenhuma dessas previsoes pode vir de um ajuste que usou o proprio vinculo. Nao usar validacao final ou teste para ajustar a sigmoide.
4. Para cada versao (bruta e calibrada), escolher o limiar de maior F1-macro exclusivamente na validacao final (2019 UNIFESP; 2018 UFRN). Grade de 0,01 a 0,99, passo 0,01; empate numerico em 1e-12 resolvido pelo maior limiar. Publicar tambem o resultado com limiar fixo 0,5. Nao otimizar limiares separadamente por sexo/raca.
5. Salvar configuracao, calibrador, variaveis, limiares e resultados de validacao antes da avaliacao do teste. Nao reajustar o classificador incorporando a validacao depois de escolher o limiar. Avaliar todos os quatro modelos e as duas versoes, sem trocar a versao principal pelo resultado do teste.

Mudancas em relacao ao protocolo antigo: treino maior na UFRN; F1-macro para escolher limiar em vez de F1 apenas da evasao; probabilidades brutas como principal e calibradas como sensibilidade. Portanto, eventual melhora nao pode ser atribuida exclusivamente ao treino maior. Para isolar esse efeito seria necessaria uma comparacao adicional mantendo todo o restante igual.

## 4. Metricas e referencias

| Medida | Uso e interpretacao |
|---|---|
| F1-macro | Metrica principal de classificacao: media dos F1 das duas classes, com pesos iguais; 0 a 1, maior e melhor. |
| F1 da evasao e F1 da classe 0 | Mostrar desempenho em cada classe. F1 = 2TP/(2TP+FP+FN), tomando cada classe como positiva. |
| F1-weighted | Complementar: media ponderada pela frequencia das classes; pode esconder erros na classe menor. Nao e balanceamento do treino. |
| Precisao, recall e matriz de confusao | Informar falsos alarmes e evasoes nao detectadas; publicar TP, FP, FN, TN e denominadores. |
| Acuracia e acuracia balanceada | Complementares. Balanceada = media do recall das duas classes. |
| AP e ROC-AUC | Avaliam ordenacao sem fixar limiar. AP e average precision, nao area trapezoidal da curva PR; acompanhar prevalencia positiva da amostra avaliada. |
| Brier e log-loss | Avaliam probabilidades; menor e melhor. Brier nao mede somente calibracao. Incluir curva de calibracao. |

Usar `f1_score(..., average='macro', labels=[0,1], zero_division=0)` e publicar F1 por classe. Precisao sem nenhuma predicao positiva: valor computacional 0, acompanhado de aviso de que nao houve alertas. Uma particao sem ambas as classes e falha de validacao, nao resultado a completar artificialmente.

Referencias em cada experimento: predizer sempre a classe majoritaria do treino; predizer sempre evasao; probabilidade constante igual a prevalencia do treino. Comparar modelos nas mesmas linhas e particoes. Nao considerar AP alta uma vantagem entre instituicoes com prevalencias e tarefas diferentes.

O modelo de destaque sera indicado pelo F1-macro na validacao, desempate por menor Brier e depois pela ordem logistica, Naive Bayes, Random Forest, MLP. No teste, reportar todos, inclusive pioras. O ranking descritivo do teste nao autoriza novas escolhas. Nao prometer um valor minimo de desempenho.

## 5. Experimento complementar: validacao cruzada

Manter o teste temporal fora desta atividade. Usar somente desenvolvimento: UNIFESP 2014-2019 (1308); UFRN 2014-2018 (5590). Assim, nao colocar os seis anos inteiros da UFRN na busca de configuracoes.

Planejar 5 folds externos estratificados, com 3 repeticoes e sementes 20261030, 20261031 e 20261032. Para cada repeticao, `StratifiedKFold(n_splits=5, shuffle=True, random_state=semente)`. Cada vinculo e avaliado uma vez por repeticao. A estratificacao preserva aproximadamente as proporcoes, nao iguala as classes.

Dentro de cada treino externo: 3 folds internos estratificados para escolher parametros por Brier; obter previsoes fora do treino para escolher o limiar por F1-macro. Na sensibilidade calibrada, o limiar deve usar probabilidades calibradas por ajuste cruzado, sem usar o rotulo da propria linha no calibrador. Reajustar no treino externo e so entao avaliar o fold externo. Nunca usar resultados externos para escolher hiperparametros, limiares ou epocas.

Reportar media e desvio-padrao amostral de F1-macro, F1 por classe, AP, ROC-AUC e Brier nos 15 folds; disponibilizar resultados por fold e por repeticao. O desvio-padrao descreve variacao entre divisoes, nao e intervalo de confianca, e os folds nao sao 15 amostras independentes.

Este experimento mede estabilidade com coortes misturadas, nao transferencia para uma coorte futura. Nao sera feito, adicionalmente, um conjunto redundante de divisoes aleatorias 70/10/20. Se houver evidencia de repeticao de pessoa, usar agrupamento na divisao, sem separar vinculos conhecidos da mesma pessoa. A unicidade de `id_discente` nao comprova unicidade de pessoa.

## 6. Controles e entregas

- Manter os 14 preditores da UNIFESP da rodada 15; idade numerica para logistica/RF/MLP e faixas no NB. Na UFRN, comparar perfil e perfil + seis indicadores academicos do primeiro semestre nos mesmos vinculos. Nao usar status, datas de saida, ano de ingresso, identificadores ou flags de auditoria como preditores.
- Imputacao UFRN, padronizacao, one-hot e discretizacao NB ajustadas somente no treino de cada divisao. Preservar ausencias e recodificacoes da base UNIFESP, sem reconstruir os rotulos por desempenho.
- Nao aplicar SMOTE nesta rodada. Pesos de classe, quando disponiveis e incluidos na grade, calculados apenas no treino; nao reamostrar validacao ou teste.
- MLP: padronizar numericas e usar log-loss. Grade e limite de iteracoes definidos antes do ajuste. Nao usar parada antecipada aleatoria automatica como se fosse validacao temporal; eventual parada deve usar uma subdivisao interna documentada. Registrar falhas de convergencia, sem ocultar execucoes ruins.
- Diagnostico de overfitting: comparar treino/validacao, curvas de aprendizado/perda quando aplicaveis, estabilidade entre folds e contagens de classe. Diferenca temporal de desempenho nao prova sozinha overfitting.
- Usar as mesmas divisoes e semente principal 20261030 para os modelos. No experimento complementar, usar as sementes predefinidas; nunca escolher a melhor semente.
- Auditoria: verificar IDs nao vazios/unicos por vinculo, alvo binario, anos esperados, ambas as classes, teste identico ao antigo e semestre academico UFRN igual ao de ingresso. Nao publicar IDs nem bases individuais.
- Os testes ja foram consultados no TCC. Esta revisao e exploratoria, nao validacao externa independente ou pre-registro. Manter registro das decisoes anteriores aos novos ajustes.

Entregas da proxima etapa: tabela com anos/N/classes por particao; grades e escolhas; metricas de todos os modelos; matrizes de confusao; curvas PR/ROC/calibracao; resultados por fold. Novos resultados nao devem substituir silenciosamente os arquivos anteriores.

## 7. Fontes metodologicas consultadas em 30/10/2026

- F1 e medias por classe: https://scikit-learn.org/stable/modules/generated/sklearn.metrics.f1_score.html
- Validacao e estratificacao: https://scikit-learn.org/stable/modules/cross_validation.html
- Selecao interna e avaliacao externa: https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html
- Calibracao e previsoes fora do treino: https://scikit-learn.org/stable/modules/calibration.html
- Prevencao de vazamento: https://scikit-learn.org/stable/common_pitfalls.html
- AP: https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html

Os percentuais, datas de corte, numero de repeticoes e prioridades de metricas sao escolhas deste estudo, nao valores obrigatorios impostos por essas referencias.
