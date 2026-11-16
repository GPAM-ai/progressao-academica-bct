# Regras de associacao da UFRN

Protocolo definido em 31/10/2026, antes da busca de regras desta rodada. Estudo exploratorio; estes dados ja foram analisados no TCC.

## Base e pergunta

Usar a base final da classificacao UFRN (`dados_processados/ml_evasao_ufrn_17/base_ml_ufrn_restrita.csv.gz`), com 6685 vinculos do curso CIENCIAS E TECNOLOGIA, coortes 2014-2019. Pergunta: quais combinacoes de perfil e desempenho no semestre de ingresso concentram cancelamento ou conclusao observados?

Preservar a selecao anterior: somente desfechos terminais, semestre academico igual ao semestre de ingresso, sem conflitos academicos e com ao menos uma disciplina avaliada. Foram excluidas saidas conhecidas no semestre de ingresso, mas a ausencia de datas de cancelamento impede garantir que os demais indicadores antecederam a saida. A media das notas e media simples das medias finais por turma, nao CR institucional.

Essa amostra nao inclui todos os ingressantes: ativos e casos sem desempenho elegivel ficaram fora. Nao e a mesma tarefa das regras UNIFESP, que tambem incluia ativos. Nao interpretar confianca como probabilidade futura, incidencia em prazo fixo ou efeito independente.

## Variaveis e tratamento

- Perfil: sexo, raca/cor (categorias institucionais originais), cotista, idade de ingresso aproximada e forma de ingresso.
- Perfil + academico: as cinco anteriores, faixa de media das notas, faixa da proporcao de reprovacoes e existencia de reprovacao por falta no semestre de ingresso.
- Idade = ano de ingresso menos ano de nascimento: ate 19, 20-24, 25-29, 30 ou mais. Nao e idade exata por data.
- Media das notas: [0,3), [3,5), [5,7), [7,10]. Faixas exploratorias fixas, nao regras administrativas de aprovacao.
- Proporcao de reprovacoes: zero; maior que zero e menor que 50%; 50% a menos de 100%; 100% das disciplinas avaliadas. Estas nao representam necessariamente todas as disciplinas em que houve matricula.
- Reprovacao por falta: alguma se a proporcao de reprovacoes por falta for maior que zero; nenhuma caso contrario.
- Casos completos nos dois blocos, sem imputacao e sem criar item de nao informado. Antes da busca, foram encontrados 6340 vinculos completos de perfil; todos eles possuem os tres indicadores academicos. Os dois blocos devem conter exatamente os mesmos IDs.
- Escola EXCLUIDA de todos os blocos por decisao da autora: 5465/6685 ausentes (81,8%). Nao havera bloco suplementar com escola.
- Renda EXCLUIDA: 5524/6685 ausentes (82,6%); o dicionario a descreve como renda do discente no periodo, sem esclarecer equivalencia com renda familiar. Ha valores extremos que precisam de auditoria propria. Nao converter silenciosamente em faixas familiares ou salarios minimos.
- Nao incluir idade e sua versao numerica juntas, numero de reprovacoes junto da proporcao, ano/coorte, IDs, status ou datas no antecedente.

## Regras e denominadores

Apriori e FP-Growth, implementados em mlxtend. Transacao = um vinculo com um item por variavel e um item de desfecho. Consequente unico: evasao (`CANCELADO`) ou conclusao (`CONCLUIDO`/`FORMADO`); antecedente com uma a tres caracteristicas.

Apriori usa `low_memory=True` para limitar consumo de memoria, sem mudar os criterios ou o conjunto esperado de itemsets. Esse modo foi comparado ao padrao nos testes.

Criterios principais, mantidos da analise UNIFESP: suporte conjunto >=2%, antecedente com >=50 vinculos, >=20 casos conjuntos e lift >=1,20. Busca com suporte de 1%, sensibilidades de 1% e 5%, comprimento maximo de quatro itens contando o desfecho. Nao exigir confianca >=50%, pois a frequencia dos dois desfechos difere.

Suporte = n(A e Y)/N; confianca = n(A e Y)/n(A); lift = confianca / frequencia de Y no mesmo bloco e recorte. Publicar N, n(A), n(A e Y), frequencia geral e diferenca em pontos percentuais. Mostrar tambem razao observado/esperado pela composicao de coortes do antecedente, apenas descritiva. Alta confianca de cancelamento pode refletir sua frequencia elevada, sem regra informativa.

IC de Wilson para a confianca: pontual/descritivo, sem correcao pela busca ou pelo agrupamento. Nao fazer afirmacoes de significancia ou causalidade com esses intervalos. Grupos se sobrepoem; regras nao isolam efeitos.

Guardar todas as candidatas e marcar redundancia: regra mais longa e redundante quando uma subregra de mesmo consequente tem confianca igual ou maior. Para figuras, selecionar ate seis nao redundantes por bloco/desfecho, por lift decrescente, n conjunto decrescente e ID como desempate. Publicar tambem regras simples para facilitar interpretacao e nao depender apenas de exemplos extensos.

## Coortes e verificacao

- Descricao principal: 2014-2019.
- Descoberta: 2014-2017.
- Verificacao: 2018-2019, sem busca de novas regras nesse subconjunto.
- Congelar regras descobertas antes de calcular suas metricas em 2018-2019; verificar sem sobreposicao de IDs. Esse recorte de verificacao ja foi explorado em ML; nao e um teste inedito.
- Na verificacao, usar os mesmos limites de suporte, contagens e lift e guardar tambem as regras que falham. Frequencia geral de cada desfecho recalculada nas coortes de verificacao.
- Concordancia entre Apriori e FP-Growth e uma verificacao de implementacao, nao duas confirmacoes independentes. Nao alterar os limites para obter mais regras.

## Reproducao e entregas

Notebook novo e executado, modulo de apoio, tabelas agregadas, figuras e resumo curto. Guardar hashes das fontes, do protocolo e do codigo; conferir que base, notebooks e resultados ML anteriores nao foram modificados. Nenhum treinamento de classificadores ou validacao cruzada sera iniciado. Nao publicar matrizes de transacoes ou dados individuais.

Fontes locais: dicionarios UFRN `socioeconomicos/dados-socio-economicos-discentes.pdf` e `informacoes_academicas/dicionario-de-dados---matriculas-em-componentes.pdf`; auditoria e modulo `bct_ml_ufrn.py`. Metodos consultados em 31/10/2026:

- https://rasbt.github.io/mlxtend/user_guide/frequent_patterns/apriori/
- https://rasbt.github.io/mlxtend/user_guide/frequent_patterns/fpgrowth/
- https://rasbt.github.io/mlxtend/user_guide/frequent_patterns/association_rules/
