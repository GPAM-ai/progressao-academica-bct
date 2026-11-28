# Progressão acadêmica e evasão - BCT
Investigação de padrões da evasão e progressão acadêmica em cursos de Bacharelado Interdisciplinar em Ciência e Tecnologia (BCT) em universidades públicas brasileiras

## Dataset e demonstração

- [Dataset no Zenodo](https://doi.org/10.5281/zenodo.24501383), versão 1.0.0, sob licença [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/legalcode).
- [Demonstração da UFRN no Streamlit](https://bct-predicao-ufrn.streamlit.app/) e [código do aplicativo](https://github.com/isabele-nascimento/bct-predicao). A demonstração é exploratória e não foi validada para prever saídas futuras ou orientar decisões individuais.

**Como citar o dataset:** Nascimento, I. de L. (2026). *Bases analíticas de evasão, permanência e conclusão em Bacharelados em Ciência e Tecnologia da UNIFESP, UFRN e UNIFAL-MG* (versão 1.0.0) [Dataset]. Zenodo. [10.5281/zenodo.24501383](https://doi.org/10.5281/zenodo.24501383).

## Resultados em destaque

| Recorte | Resultado | Onde ver os detalhes |
| --- | --- | --- |
| UNIFESP, UFRN e UNIFAL-MG | 17.669 vínculos de ingresso de 2014 a 2024. As instituições têm coberturas e tempos de acompanhamento distintos. | [Análise exploratória](notebooks/02_analise_exploratoria.ipynb) |
| UNIFESP | Entre 1.114 vínculos com saída observada e informações completas, renda familiar de até três salários mínimos esteve associada a maior chance de evasão frente à conclusão (OR ajustada 1,73; IC95%: 1,27 a 2,35). O resultado não representa todos os ingressantes. | [Modelo socioeconômico](notebooks/06_ampliacao_e_robustez_unifesp.ipynb) |
| UFRN | Na classificação retrospectiva de cancelamento versus conclusão, a ROC-AUC no teste temporal passou de 0,566–0,587 (perfil) para 0,814–0,824 (perfil e desempenho do primeiro semestre). Sem datas de cancelamento suficientes, não é possível confirmar que o desempenho antecedeu todas as saídas. | [Avaliação da UFRN](notebooks/20_avaliacao_ml_ufrn.ipynb) |

![Curvas de incidência acumulada de evasão e conclusão ao longo do tempo na UNIFESP](docs/figuras/evasao_conclusao_unifesp.png)

*UNIFESP: incidência acumulada de evasão e conclusão pelo estimador de Aalen–Johansen, entre 2.983 vínculos com datas válidas. As curvas não representam todos os ingressantes. Veja a [análise de sobrevivência](notebooks/09_sobrevivencia_exploratoria_unifesp.ipynb).*

## Análises do TCC

O [índice dos notebooks](notebooks/README.md) relaciona cada análise às partes
do trabalho. As tabelas e figuras das execuções estão salvas nos arquivos.
As versões finais de ML estão nos notebooks **19/20** (avaliação temporal,
validação cruzada e importância) e **22/23** (MLP com Optuna, XGBoost e SVM).

As bases individuais não estão neste repositório. Para reexecutar, consulte
[entradas e ambiente](docs/REPRODUCAO.md). Os três notebooks originalmente
adicionados foram preservados, com seu escopo indicado no índice.

## Fontes dos dados

Os dados institucionais foram obtidos nos portais oficiais:

- [UNIFESP — Portal de Dados Abertos](https://dadosabertos.unifesp.br/)
- [UFRN — Portal de Dados Abertos](https://dados.ufrn.br/)
- [UNIFAL-MG — Portal de Dados Abertos](https://sistemas.unifal-mg.edu.br/app/si3/home.php)

Os portais podem atualizar seus arquivos. Os recortes e as bases utilizadas
em cada análise estão descritos nos notebooks e na documentação de reprodução.
