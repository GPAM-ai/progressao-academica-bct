"""Extensao auditavel da associacao entre saidas observadas na UNIFESP."""
from pathlib import Path
import hashlib
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FormatStrFormatter, NullLocator
import bct_estatistica as est
from patsy import build_design_matrices
from scipy.special import expit, logit
from scipy.stats import chi2, chi2_contingency

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/ampliacao_estatistica_2026_09'
BASE_VARS = ['trabalha_bin', 'renda_baixa', 'superior_familiar', 'homem', 'idade5', 'noturno']
CONTROLES = ['homem', 'idade5', 'noturno', 'C(ano_ingresso)']
BASE_TERMS = ['trabalha_bin', 'renda_baixa', 'superior_familiar']
CAT = {
    'escola_modelo': ['Particular', 'Pública', 'Mista/parcial'],
    'raca_modelo': ['Branca', 'Parda', 'Preta', 'Amarela'],
    'renda3': ['Mais de 6 SM', 'Mais de 3 a 6 SM', 'Até 3 SM'],
    'familiar4': ['Superior completo/pós', 'Superior incompleto', 'Médio completo', 'Abaixo de médio completo'],
}


def salvar(d, nome):
    (OUT / 'tabelas').mkdir(parents=True, exist_ok=True)
    d.to_csv(OUT / 'tabelas' / (nome + '.csv'), index=False, encoding='utf-8-sig')
    return d


def figura(fig, nome):
    (OUT / 'figuras').mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    for ext in ['png', 'pdf']:
        fig.savefig(OUT / 'figuras' / f'{nome}.{ext}', dpi=160, bbox_inches='tight')
    return fig


def revisar_cotas(base):
    b = base.copy()
    b['cota_auditada_anterior'] = b.cota_auditada
    # Na UNIFESP o indicador foi derivado da descricao, nao de uma segunda fonte.
    desconhecida = b.instituicao.eq('UNIFESP') & ~est.eda.informado(b.tipo_cota)
    b.loc[desconhecida, 'cota_auditada'] = pd.NA
    mudou = b.cota_auditada.astype('string').fillna('Ausente').ne(b.cota_auditada_anterior.astype('string').fillna('Ausente'))
    d = b[mudou].assign(motivo='Indicador derivado de descrição não informativa')
    audit = d.groupby(['instituicao', 'ano_ingresso', 'tipo_cota', 'motivo'], dropna=False).size().reset_index(name='n')
    salvar(audit, '00_correcao_cota')
    return b


def preparar(base):
    u = est.preparar_unifesp(base)
    u = u[u.ano_ingresso.between(2016, 2021)].copy()
    for c in BASE_VARS:
        u[c] = pd.to_numeric(u[c], errors='coerce').astype(float)
    u['escola_modelo'] = u.escola_eda.map({
        'Integralmente particular (com/sem bolsa)': 'Particular',
        'Integralmente pública': 'Pública', 'Trajetória mista/parcial': 'Mista/parcial'})
    u['raca_modelo'] = u.raca_cor_eda.where(u.raca_cor_eda.isin(CAT['raca_modelo']))
    u['cota_modelo'] = u.cota_auditada.map({'Sim': 1., 'Não': 0.})
    u['conflito_cota_escola'] = (u.cota_modelo.eq(1) & u.escola_modelo.eq('Particular') &
                                u.tipo_cota.map(est.eda.normalizar).str.contains('ESCOLAS PUBLICAS', na=False))
    u.loc[u.conflito_cota_escola, 'cota_modelo'] = np.nan
    renda = est.socio.limpar(u.faixa_renda_familiar).map(est.eda.normalizar)
    meio = [est.eda.normalizar(f'Mais de {i} a {i+1} salários mínimos') for i in range(3, 6)]
    u['renda3'] = np.where(u.renda_baixa.eq(1), 'Até 3 SM',
                         np.where(renda.isin(meio), 'Mais de 3 a 6 SM',
                                  np.where(u.renda_baixa.eq(0), 'Mais de 6 SM', None)))
    ordem = {'Abaixo de médio completo': 0, 'Médio completo': 1,
             'Superior incompleto': 2, 'Superior completo ou pós': 3}
    pais = pd.DataFrame({c: est.socio.limpar(u[c]).map(est.socio.escolaridade).map(ordem)
                         for c in ['escolaridade_pai', 'escolaridade_mae']})
    maior = pais.max(axis=1).where(pais.notna().all(axis=1) | pais.eq(3).any(axis=1))
    u['familiar4'] = maior.map({0: 'Abaixo de médio completo', 1: 'Médio completo',
                               2: 'Superior incompleto', 3: 'Superior completo/pós'})
    for c, cats in CAT.items():
        u[c] = pd.Categorical(u[c], categories=cats)
    u['terminal'] = u.evasao_terminal.notna()
    u['original'] = u.terminal & u.questionario.eq(1) & u[BASE_VARS].notna().all(axis=1)
    u['comum'] = u.original & u[['escola_modelo', 'raca_modelo']].notna().all(axis=1)
    u['comum_cota'] = u.comum & u.cota_modelo.notna()
    u['comum_detalhe'] = u.comum & u[['renda3', 'familiar4']].notna().all(axis=1)
    return u


def auditar_selecao(u):
    etapas = [('Coortes 2016–2021', pd.Series(True, index=u.index)),
              ('Saídas observadas', u.terminal), ('Saídas com questionário', u.terminal & u.questionario.eq(1)),
              ('M0 original', u.original), ('M0/M1/M2 comum', u.comum),
              ('M2/M3 cota comum', u.comum_cota), ('M2/M4 detalhe comum', u.comum_detalhe)]
    fluxo = []
    for nome, mask in etapas:
        g = u[mask]
        fluxo.append(dict(etapa=nome, n=len(g), **{s: int(g.status_padronizado.eq(s).sum()) for s in est.STATUS}))
    detalhes = []
    vars = ['ano_ingresso', 'status_padronizado', 'sexo_eda', 'idade_faixa', 'turno',
            'raca_cor_eda', 'escola_eda', 'cota_auditada']
    cenarios = [('saida_observada', u, 'terminal'), ('questionario_entre_saidas', u[u.terminal], 'questionario'),
                ('ampliado_entre_saidas', u[u.terminal], 'comum')]
    for nome, d, flag in cenarios:
        for status in ['Todos', 'evasao', 'conclusao']:
            g = d if status == 'Todos' else d[d.status_padronizado.eq(status)]
            mask = g[flag].astype(bool)
            for c in vars:
                s = g[c].astype('string').fillna('Sem informação')
                for valor in sorted(s.unique()):
                    n1, n0 = int(mask.sum()), int((~mask).sum())
                    a, b = int((s.eq(valor) & mask).sum()), int((s.eq(valor) & ~mask).sum())
                    p1, p0 = 100*a/n1 if n1 else np.nan, 100*b/n0 if n0 else np.nan
                    detalhes.append(dict(cenario=nome, status=status, variavel=c, categoria=valor,
                                         n_incluidos=n1, n_excluidos=n0, incluidos=a, excluidos=b,
                                         pct_incluidos=p1, pct_excluidos=p0, diferenca_pp=p1-p0))
    faltas = []
    for c in BASE_VARS + ['escola_modelo', 'raca_modelo', 'cota_modelo', 'renda3', 'familiar4']:
        for status, g in u[u.terminal].groupby('status_padronizado'):
            faltas.append(dict(variavel=c, status=status, n=len(g), faltantes=int(g[c].isna().sum()),
                               percentual_faltante=100*g[c].isna().mean()))
    salvar(pd.DataFrame(faltas), '03_faltantes_entre_saidas')
    recod = []
    for original, novo in [('tipo_escola_em', 'escola_modelo'), ('raca_cor', 'raca_modelo'),
                          ('faixa_renda_familiar', 'renda3')]:
        d = u[u.terminal][[original, novo]].astype('string').fillna('Sem categoria no modelo')
        for (a, b), n in d.groupby([original, novo], dropna=False).size().items():
            recod.append(dict(campo=original, original=a, recodificado=b, n=n))
    salvar(pd.DataFrame(recod), '04_recodificacoes')
    conflito = u[u.terminal & u.conflito_cota_escola].groupby(['ano_ingresso', 'tipo_cota', 'tipo_escola_em']).size().reset_index(name='n')
    salvar(conflito, '04b_conflito_cota_escola')
    return salvar(pd.DataFrame(fluxo), '01_fluxo'), salvar(pd.DataFrame(detalhes), '02_selecao_perfis')


def especificacoes(u):
    orig = u[u.original].copy()
    comum = u[u.comum].copy()
    cota = u[u.comum_cota].copy()
    detalhe = u[u.comum_detalhe].copy()
    escola = BASE_TERMS + ['C(escola_modelo)']
    ampliado = escola + ['C(raca_modelo)']
    detalhado = ['trabalha_bin', 'C(renda3)', 'C(familiar4)', 'C(escola_modelo)', 'C(raca_modelo)']
    return [('M0_original', orig, BASE_TERMS), ('M0_comum', comum, BASE_TERMS),
            ('M1_escola', comum, escola), ('M2_ampliado', comum, ampliado),
            ('M2_referencia_cota', cota, ampliado), ('M3_cota', cota, ampliado + ['cota_modelo']),
            ('M2_referencia_detalhe', detalhe, ampliado), ('M4_detalhado', detalhe, detalhado)]


def ajustar(d, termos):
    formula = 'evasao_terminal ~ ' + ' + '.join(termos + CONTROLES)
    with warnings.catch_warnings(record=True) as avisos:
        warnings.simplefilter('always')
        fit = est.smf.glm(formula, d, family=est.sm.families.Binomial(), missing='raise').fit(maxiter=200)
    if not fit.converged or not np.isfinite(fit.params).all():
        raise ValueError('Modelo sem convergência')
    if np.linalg.matrix_rank(fit.model.exog) != fit.model.exog.shape[1]:
        raise ValueError('Matriz sem posto completo')
    if (fit.bse > 10).any() or any('separation' in str(w.message).lower() for w in avisos):
        raise ValueError('Separação ou coeficientes instáveis')
    return fit, '; '.join(str(w.message) for w in avisos)


def executar_modelos(u):
    coef, testes, diagnosticos, configs, contagens, correlacoes = [], [], [], [], [], []
    fits = {}
    for nome, d, termos in especificacoes(u):
        configs.append(dict(modelo=nome, n=len(d), formula='evasao_terminal ~ ' + ' + '.join(termos + CONTROLES),
                            amostra_sha256=hashlib.sha256('\n'.join(sorted(d.id_aluno)).encode()).hexdigest()))
        for c in ['escola_modelo', 'raca_modelo', 'cota_modelo', 'renda3', 'familiar4']:
            tab = pd.crosstab(d[c], d.status_padronizado)
            for cat, row in tab.iterrows():
                contagens.append(dict(modelo=nome, variavel=c, categoria=cat,
                                       evasao=int(row.get('evasao', 0)), conclusao=int(row.get('conclusao', 0))))
        try:
            fit, avisos = ajustar(d, termos)
        except ValueError as exc:
            diagnosticos.append(dict(modelo=nome, n=len(d), convergiu=False, avisos=str(exc)))
            continue
        fits[nome] = (fit, d)
        ci = fit.conf_int()
        for term in fit.params.index:
            coef.append(dict(modelo=nome, termo=term, n=len(d), beta=fit.params[term],
                             OR=np.exp(fit.params[term]), IC95_inf=np.exp(ci.loc[term, 0]),
                             IC95_sup=np.exp(ci.loc[term, 1]), p_wald_pontual=fit.pvalues[term]))
        for term in termos:
            reduced, _ = ajustar(d, [t for t in termos if t != term])
            lr = max(0., 2*(fit.llf-reduced.llf))
            df = len(fit.params)-len(reduced.params)
            testes.append(dict(modelo=nome, variavel=term, n=len(d), LR=lr, gl=df, p=chi2.sf(lr, df)))
        infl = fit.get_influence()
        cook = infl.cooks_distance[0]
        diagnosticos.append(dict(modelo=nome, n=len(d), parametros=len(fit.params),
                                 evasoes=int(d.evasao_terminal.sum()), convergiu=True,
                                 numero_condicao=float(np.linalg.cond(fit.model.exog)),
                                 maior_erro_padrao=float(fit.bse.max()), max_alavancagem=float(infl.hat_matrix_diag.max()),
                                 cook_max=float(cook.max()), n_cook_maior_4_n=int((cook > 4/len(d)).sum()), avisos=avisos))
    test = pd.DataFrame(testes)
    test['p_holm'] = np.nan
    for _, g in test.groupby('modelo'):
        test.loc[g.index, 'p_holm'] = est.multipletests(g.p, method='holm')[1]
    for c in ['escola_modelo', 'raca_modelo', 'renda3']:
        tab = pd.crosstab(u.loc[u.comum_cota, c], u.loc[u.comum_cota, 'cota_modelo'])
        for valor, row in tab.iterrows():
            correlacoes.append(dict(variavel=c, categoria=valor, nao_cotista=int(row.get(0, 0)),
                                    cotista=int(row.get(1, 0)), total=int(row.sum())))
    salvar(pd.DataFrame(configs), '05_especificacoes')
    salvar(pd.DataFrame(contagens), '06_categorias_modelos')
    salvar(pd.DataFrame(diagnosticos), '07_diagnosticos')
    salvar(pd.DataFrame(correlacoes), '08_suporte_cotas')
    return fits, salvar(pd.DataFrame(coef), '09_coeficientes'), salvar(test, '10_testes_globais')


def media_gradiente(x, beta):
    p = expit(x @ beta)
    return float(p.mean()), (p*(1-p)) @ x / len(x)


def padronizar(fit, d, campo, valores):
    resultados = []
    cov = fit.cov_params().to_numpy()
    ref = None
    for valor in valores:
        grid = d.copy()
        grid[campo] = valor
        spec = getattr(fit.model.data, 'design_info', None)
        if spec is None:
            spec = fit.model.data.model_spec
        x = np.asarray(build_design_matrices([spec], grid)[0])
        assert len(x) == len(d), 'A padronizacao nao pode descartar linhas.'
        p, grad = media_gradiente(x, fit.params.to_numpy())
        if ref is None:
            ref = (p, grad)
        se = np.sqrt(max(0., grad @ cov @ grad))
        lo, hi = expit(logit(p) + np.array([-1, 1])*1.96*se/(p*(1-p)))
        delta = grad-ref[1]
        se_diff = np.sqrt(max(0., delta @ cov @ delta))
        diff = p-ref[0]
        resultados.append(dict(variavel=campo, categoria=valor, referencia=valores[0], n=len(d),
                                percentual=100*p, IC95_inf=100*lo, IC95_sup=100*hi,
                                diferenca_pp=100*diff, diferenca_IC95_inf=100*(diff-1.96*se_diff),
                                diferenca_IC95_sup=100*(diff+1.96*se_diff)))
    return pd.DataFrame(resultados)


def probabilidades(fits):
    fit, d = fits['M2_ampliado']
    rows = [padronizar(fit, d, c, valores) for c, valores in
            [('escola_modelo', CAT['escola_modelo']), ('raca_modelo', CAT['raca_modelo']),
             ('trabalha_bin', [0., 1.]), ('renda_baixa', [0., 1.]), ('superior_familiar', [0., 1.])]]
    return salvar(pd.concat(rows, ignore_index=True), '11_probabilidades_ajustadas')


def cramer(d, x):
    tab = pd.crosstab(d[x], d.status_padronizado).to_numpy()
    if tab.size == 0 or min(tab.shape) < 2:
        return np.nan
    n, (r, k) = tab.sum(), tab.shape
    den = min(r-1-(r-1)**2/(n-1), k-1-(k-1)**2/(n-1))
    if den <= 0:
        return np.nan
    return np.sqrt(max(0., chi2_contingency(tab, correction=False).statistic/n-(r-1)*(k-1)/(n-1))/den)


def auditar_magnitudes(base):
    rows, agrupados = [], []
    for ies, g in base.groupby('instituicao'):
        for campo, label in est.PERFIS.items():
            d = g.assign(**{campo: est.socio.limpar(g[campo])}).dropna(subset=[campo, 'status_padronizado', 'ano_ingresso'])
            used = []
            for coorte, h in d.groupby('ano_ingresso'):
                testavel = h[campo].nunique() > 1 and h.status_padronizado.nunique() > 1
                if testavel:
                    used.append(h)
                rows.append(dict(instituicao=ies, variavel=label, coorte=int(coorte), n=len(h),
                                 contribui_teste=testavel, V_coorte=cramer(h, campo)))
            z = pd.concat(used) if used else d.iloc[:0]
            agrupados.append(dict(instituicao=ies, variavel=label, n_informado=len(d), n_testado=len(z),
                                  V_todos_informados=cramer(d, campo), V_coortes_testaveis_agrupadas=cramer(z, campo)))
    return salvar(pd.DataFrame(agrupados), '12_magnitude_denominadores'), salvar(pd.DataFrame(rows), '13_V_por_coorte')


def perfis_revisados(base):
    rows = []
    for ies, g in base.groupby('instituicao'):
        for campo, label in est.PERFIS.items():
            d = g.assign(**{campo: est.socio.limpar(g[campo])})
            rows.append(dict(instituicao=ies, variavel=label, **est.teste_estratificado(d, campo)))
    return salvar(est.holm(pd.DataFrame(rows), 'instituicao'), '15_testes_perfis_revisados')


def auditar_tempos(base):
    rows = []
    for (ies, st), g in base.groupby(['instituicao', 'status_padronizado']):
        valid = g.evento_tempo_descritivo_eda
        rows.append(dict(instituicao=ies, status=st, n=len(g), n_tempo_evento_coerente=int(valid.sum()),
                         percentual_tempo_evento_coerente=100*valid.mean(),
                         ingresso_min=int(g.ano_ingresso.min()), ingresso_max=int(g.ano_ingresso.max()),
                         ano_evento_min=g.ano_evento.min(), ano_evento_max=g.ano_evento.max(),
                         semestre_ingresso_assumido=int(g.semestre_ingresso_assumido.sum())))
    return salvar(pd.DataFrame(rows), '14_limites_temporais')


def graficos(fluxo, probs, coef):
    d = fluxo.set_index('etapa').loc[['Saídas observadas', 'Saídas com questionário', 'M0/M1/M2 comum']]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    d[['evasao', 'conclusao']].plot.barh(ax=ax, color=['#bb5c59', '#327c69'])
    ax.set_xlabel('Vínculos'); ax.set_ylabel(''); ax.set_title('UNIFESP 2016–2021 | composição da amostra', pad=38)
    ax.legend(['Evasão', 'Conclusão'], loc='lower right', bbox_to_anchor=(1, 1.01), ncol=2, frameon=False)
    figura(fig, '01_selecao'); plt.show()
    d = probs[probs.variavel.eq('escola_modelo')]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.errorbar(d.percentual, np.arange(len(d)), xerr=[d.percentual-d.IC95_inf, d.IC95_sup-d.percentual], fmt='o', capsize=4)
    ax.set_yticks(np.arange(len(d)), d.categoria)
    ax.set_xlim(0, 100); ax.set_xlabel('Evasão versus conclusão estimada (%) | IC95% pontual')
    ax.set_title(f'Escola de origem | ajuste M2, n={int(d.n.iloc[0])}\nSaídas observadas, não risco de todos os ingressantes', fontsize=11)
    figura(fig, '02_escola_ajustada'); plt.show()
    models = ['M0_comum', 'M1_escola', 'M2_ampliado']
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True)
    for ax, term in zip(axes, BASE_TERMS):
        d = coef[coef.modelo.isin(models) & coef.termo.eq(term)].set_index('modelo').loc[models]
        ax.errorbar(d.OR, range(3), xerr=[d.OR-d.IC95_inf, d.IC95_sup-d.OR], fmt='o', capsize=3)
        ax.axvline(1, ls='--', color='grey'); ax.set_xscale('log')
        low, high = ax.get_xlim()
        ax.xaxis.set_major_locator(FixedLocator([v for v in [.5, .75, 1, 1.5, 2, 3] if low <= v <= high]))
        ax.xaxis.set_major_formatter(FormatStrFormatter('%g'))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_yticks(range(3), ['M0 comum', '+ escola', '+ raça/cor'])
        ax.set_title({'trabalha_bin': 'Trabalho', 'renda_baixa': 'Renda até 3 SM', 'superior_familiar': 'Superior familiar'}[term])
        ax.set_xlabel('OR e IC95% pontual')
    fig.suptitle('Mesmos vínculos em cada modelo | associações condicionais')
    figura(fig, '03_comparacao_modelos'); plt.show()
