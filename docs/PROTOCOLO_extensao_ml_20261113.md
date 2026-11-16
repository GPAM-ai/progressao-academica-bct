# Extensao da comparacao temporal: MLP, XGBoost e SVM

Protocolo definido antes dos novos ajustes. Experimentos anteriores preservados.

## Bases e divisoes

Reutilizar `bct_ml_avaliacao.load`, incluindo verificacao do manifesto das fontes.
UNIFESP: evasao em ate quatro anos; treino 2014-2018 (1064), validacao 2019
(244), teste 2020-2021 (360). UFRN: cancelamento versus conclusao observados,
somente vinculos com desfecho; treino 2014-2017 (4464), validacao 2018 (1126),
teste 2019 (1095). UFRN: perfil e perfil mais desempenho do primeiro semestre,
nos mesmos estudantes. UNIFESP: perfil. Mesmas variaveis dos notebooks 19/20.
Nao incluir identificador, ano de ingresso, situacao ou data de saida como preditor.

Selecao de parametros em tres divisoes temporais internas ao treino:
UNIFESP valida 2016, 2017, 2018; UFRN valida 2015, 2016, 2017. Cada ajuste usa
somente anos anteriores ao respectivo ano de validacao. Menor Brier medio
(peso igual por divisao); desempate pela ordem dos candidatos.

## Buscas

- MLP: Optuna TPE, semente 20261113, 24 tentativas por bloco, sem poda.
  Arquiteturas 16, 32, 64, 128, 32-16, 64-32, 64-32-16; alpha entre
  0.0001 e 10 e taxa inicial entre 0.0001 e 0.01, em escala logaritmica.
  Primeira tentativa reproduz os parametros selecionados anteriormente.
  ReLU, Adam, log-loss com regularizacao L2, lote 128, ate 400 epocas,
  tolerancia 0.0001, 20 epocas sem melhora da perda de treino, sem early
  stopping com reserva aleatoria. Semente do estimador: 20261030.
- XGBoost: 12 configuracoes, profundidade 2/4/6, learning_rate 0.03/0.1,
  peso positivo 1 ou razao negativos/positivos calculada no treino de cada
  divisao. 300 arvores, subsample=0.8, colsample_bytree=0.8, reg_lambda=1,
  objective=binary:logistic, tree_method=hist, um thread. Sem early stopping.
- SVM RBF: 12 configuracoes, C=0.1/1/10, gamma=scale/0.01, class_weight
  nulo/balanced. Probabilidades por CalibratedClassifierCV sigmoide, tres
  folds estratificados embaralhados dentro de cada treino, ensemble=False.
  O pipeline inteiro, inclusive preparo, e reajustado dentro desses folds.
  Essa calibracao interna nao e temporal; a avaliacao externa e temporal.
  Nao usar SVC(probability=True) nem calibrar no teste.

## Comparacao

Preparo identico ao anterior: categorias ausentes explicitas, one-hot;
numericas com mediana e padronizacao, ajustadas exclusivamente em cada treino.
Nao usar SMOTE. MLP/XGBoost usam probabilidades sem calibracao posterior;
SVM precisa de calibracao para converter escores em probabilidades.

Depois de escolher os hiperparametros, ajustar no treino inteiro. Escolher
limiar entre 0.01 e 0.99 pelo F1-macro da validacao final (empate: maior limiar).
Escolher familia pelo F1-macro dessa mesma validacao, desempate por Brier e
ordem predefinida: logistica, NB, RF, MLP anterior, MLP Optuna, XGBoost, SVM.
Comparar com as versoes brutas anteriores, no mesmo limiar selecionado por
F1-macro. Salvar todas as escolhas antes de calcular resultados do teste.
Nao reajustar em treino+validacao nesta comparacao.

Reportar treino/validacao/teste: F1-macro, F1 de cada classe, F1-weighted,
precisao, recall, acuracia, acuracia balanceada, AP, ROC-AUC, Brier, log-loss
e TN/FP/FN/TP. Tambem registrar limiar 0.5 como sensibilidade, sem substituir
o principal. AP sempre acompanhada da prevalencia. Sem nova CV longa.

## Limites e reproducao

O teste ja foi examinado no TCC: trata-se de extensao exploratoria, nao de
validacao independente. Mesmo com parametros escolhidos sem o teste,
novas tentativas motivadas por resultados anteriores podem gerar otimismo.
Os orcamentos de busca diferem e nao permitem atribuir ganhos so ao algoritmo.
UNIFESP e UFRN tem alvos diferentes. Na UFRN nao ha data de cancelamento
suficiente para assegurar que o desempenho antecede a saida. Nenhuma dessas
comparacoes valida automaticamente um preditor publico de risco individual.

Notebooks 22/23 executam buscas com checkpoints por configuracao. Codigos,
versoes, fontes e escolhas ficam registrados; modelos e previsoes individuais
ficam em dados_processados, separados dos resumos agregados. Nao publicar
bases individuais ou esses artefatos sem revisao especifica de privacidade.
