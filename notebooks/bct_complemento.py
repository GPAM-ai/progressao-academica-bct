"""Contrastes raciais e perfil de trabalho, preservando as analises anteriores."""
from itertools import combinations
from pathlib import Path
import hashlib

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import chi2
import bct_ampliacao as amp
import bct_interseccoes as inter

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/complemento_perfis_08'
RACES = amp.CAT['raca_modelo']
MODEL_NAMES = ['M0_original', 'M0_comum', 'M2_ampliado']


def save(d, name):
    (OUT / 'tabelas').mkdir(parents=True, exist_ok=True)
    d.to_csv(OUT / 'tabelas' / f'{name}.csv', index=False, encoding='utf-8-sig')
    return d


def figura(fig, name):
    (OUT / 'figuras').mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    for ext in ['png', 'pdf']:
        fig.savefig(OUT / 'figuras' / f'{name}.{ext}', dpi=160, bbox_inches='tight')
    return fig


def preparar():
    b = amp.est.preparar()
    unknown = b.instituicao.eq('UNIFESP') & ~amp.est.eda.informado(b.tipo_cota)
    b.loc[unknown, 'cota_auditada'] = pd.NA
    # O modelo existente depende de turno em minusculas; nao usar inter.preparar aqui.
    return amp.preparar(b)


def modelos(u):
    fits, configs, coefs, tests = {}, [], [], []
    for name, d, terms in amp.especificacoes(u):
        if name not in MODEL_NAMES:
            continue
        fit, warnings = amp.ajustar(d, terms)
        fits[name] = (fit, d)
        configs.append(dict(modelo=name, n=len(d), evasao=int(d.evasao_terminal.sum()),
                            conclusao=int(d.evasao_terminal.eq(0).sum()),
                            formula=fit.model.formula, avisos=warnings,
                            amostra_sha256=hashlib.sha256('\n'.join(sorted(d.id_aluno)).encode()).hexdigest()))
        ci = fit.conf_int()
        for term in fit.params.index:
            coefs.append(dict(modelo=name, termo=term, beta=fit.params[term],
                              OR=np.exp(fit.params[term]), IC95_inf=np.exp(ci.loc[term, 0]),
                              IC95_sup=np.exp(ci.loc[term, 1]), p_wald=fit.pvalues[term]))
        for term in terms:
            reduced, _ = amp.ajustar(d, [t for t in terms if t != term])
            lr = max(0., 2 * (fit.llf - reduced.llf))
            df = len(fit.params) - len(reduced.params)
            tests.append(dict(modelo=name, variavel=term, n=len(d), LR=lr,
                              gl=df, p_bruto=chi2.sf(lr, df), tamanho_familia=len(terms)))
    t = pd.DataFrame(tests)
    t['p_holm'] = np.nan
    for _, g in t.groupby('modelo', sort=False):
        t.loc[g.index, 'p_holm'] = amp.est.multipletests(g.p_bruto, method='holm')[1]
    return fits, save(pd.DataFrame(configs), '01_amostras_modelos'), save(pd.DataFrame(coefs), '02_coeficientes_completos'), save(t, '03_testes_globais_RV')


def comparacao(coefs, tests):
    d = coefs[coefs.termo.isin(amp.BASE_TERMS)].copy()
    original = d[d.modelo.eq('M0_original')].copy()
    original['p_holm_wald'] = amp.est.multipletests(original.p_wald, method='holm')[1]
    original['n'], original['tamanho_familia'] = 1126, 3
    save(original, '04b_M0_original_Wald')
    t = d.merge(tests, left_on=['modelo', 'termo'], right_on=['modelo', 'variavel'], validate='one_to_one')
    t['metodo_p_bruto_e_holm'] = 'Razao de verossimilhancas'
    return save(t, '04_comparacao_M0_M2')


def vetor_contraste(names, numerator, reference):
    if numerator not in RACES or reference not in RACES or numerator == reference:
        raise ValueError('Contraste racial invalido')
    r = np.zeros(len(names))
    for category, sign in [(numerator, 1.), (reference, -1.)]:
        if category != RACES[0]:
            term = f'C(raca_modelo)[T.{category}]'
            if term not in names:
                raise ValueError(f'Coeficiente ausente: {term}')
            r[list(names).index(term)] = sign
    return r


def contrastes(fit, d):
    rows = []
    for reference, numerator in combinations(RACES, 2):
        r = vetor_contraste(fit.params.index, numerator, reference)
        test = fit.t_test(r, use_t=False)
        beta, se = float(np.asarray(test.effect).item()), float(np.asarray(test.sd).item())
        low, high = np.asarray(test.conf_int()).ravel()
        np.testing.assert_allclose(se ** 2, r @ fit.cov_params().to_numpy() @ r)
        rows.append(dict(categoria=numerator, referencia=reference, contraste=f'{numerator} / {reference}',
                         n_categoria=int(d.raca_modelo.eq(numerator).sum()),
                         n_referencia=int(d.raca_modelo.eq(reference).sum()), n_modelo=len(d),
                         beta=beta, erro_padrao=se, OR=np.exp(beta),
                         IC95_inf=np.exp(low), IC95_sup=np.exp(high),
                         p_bruto=float(np.asarray(test.pvalue).item())))
    t = pd.DataFrame(rows)
    t['p_holm'] = amp.est.multipletests(t.p_bruto, method='holm')[1]
    t['tamanho_familia'] = len(t)
    t['ic_pontual'] = True
    return save(t, '05_contrastes_raciais_M2')


def perfil_trabalho(d, field):
    rows = []
    values = d[field].astype('string').fillna(inter.MISSING)
    for category in sorted(values.unique()):
        g = d.loc[values.eq(category)]
        n, yes, no = len(g), int(g.trabalha_bin.eq(1).sum()), int(g.trabalha_bin.eq(0).sum())
        missing = n - yes - no
        lo, hi = amp.est.proportion_confint(yes, yes + no, method='wilson') if yes + no else (np.nan, np.nan)
        rows.append(dict(variavel=field, categoria=category, n_total=n, trabalha=yes,
                         nao_trabalha=no, trabalho_ausente=missing,
                         pct_trabalha_informados=100 * yes / (yes + no) if yes + no else np.nan,
                         IC95_inf=100*lo, IC95_sup=100*hi,
                         evasao=int(g.evasao_terminal.eq(1).sum()),
                         conclusao=int(g.evasao_terminal.eq(0).sum()), grupo_pequeno=n < 20))
    return pd.DataFrame(rows)


def perfis(fits):
    rows = []
    for name in ['M0_original', 'M2_ampliado']:
        _, d = fits[name]
        for field in ['sexo_eda', 'raca_cor_eda', 'status_padronizado']:
            t = perfil_trabalho(d, field)
            t['amostra'] = name
            rows.append(t)
    return save(pd.concat(rows, ignore_index=True), '06_trabalho_por_perfil_amostras')


def raca_trabalho():
    b = inter.preparar()
    coverage = b.groupby('instituicao').agg(n_total=('instituicao', 'size'),
        n_trabalho_informado=('trabalho', 'count'), n_raca_informada=('raca', 'count')).reset_index()
    save(coverage, '07_cobertura_trabalho_instituicoes')
    rows = []
    u = b[b.instituicao.eq('UNIFESP')].copy()
    for name, d in [('2014_2024', u), ('2014_2021', u[u.ano_ingresso.le(2021)])]:
        t = inter.resumo_grupos(d, ['raca', 'trabalho'])
        t['cenario'] = name
        t['instituicao'] = 'UNIFESP'
        rows.append(t)
    return save(pd.concat(rows, ignore_index=True), '08_raca_trabalho_status_descritivo')


def grafico_contrastes(t):
    fig, ax = plt.subplots(figsize=(9, 4.5))
    y = np.arange(len(t))
    ax.errorbar(t.OR, y, xerr=np.vstack([t.OR-t.IC95_inf, t.IC95_sup-t.OR]),
                fmt='o', color='#226b79', capsize=4)
    ax.axvline(1, color='#777777', linestyle='--', linewidth=1)
    ax.set_xscale('log')
    ax.set_yticks(y, t.contraste)
    ax.invert_yaxis()
    ax.set_xlabel('OR ajustada de evasão versus conclusão (IC95% pontual)')
    ax.set_title('Raça/cor no modelo M2 | UNIFESP, 2016–2021, n=1.114')
    ax.grid(axis='x', alpha=.15)
    fig.text(.5, -.02, 'Seis pares, todos apresentados. Os intervalos não são simultâneos; consultar p de Holm na tabela.',
             ha='center', fontsize=9)
    return figura(fig, '01_contrastes_raciais_M2')


def grafico_perfis(t):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.7), gridspec_kw={'width_ratios': [1, 1.4]})
    d = t[t.amostra.eq('M2_ampliado')]
    for ax, field, title in zip(axes, ['sexo_eda', 'raca_cor_eda'], ['Sexo registrado', 'Raça/cor']):
        g = d[d.variavel.eq(field)].copy()
        order = ['Feminino', 'Masculino'] if field == 'sexo_eda' else RACES
        g = g.set_index('categoria').loc[[x for x in order if x in set(g.categoria)]].reset_index()
        ax.barh(g.categoria, g.pct_trabalha_informados, color='#226b79', label='Trabalha')
        ax.barh(g.categoria, 100-g.pct_trabalha_informados, left=g.pct_trabalha_informados, color='#dbe4e6', label='Não trabalha')
        for y, r in enumerate(g.itertuples()):
            ax.text(r.pct_trabalha_informados+1, y, f'{r.trabalha}/{r.n_total} ({r.pct_trabalha_informados:.1f}%)', va='center', fontsize=9)
        ax.set_xlim(0, 100); ax.invert_yaxis()
        ax.set_xlabel('Percentual dentro de cada grupo'); ax.set_title(title)
    axes[0].legend(loc='lower right', fontsize=8)
    fig.suptitle('Trabalho na amostra comum M0/M2 | UNIFESP, 2016–2021, n=1.114', y=1.03)
    return figura(fig, '02_trabalho_por_sexo_raca_amostra_comum')


def grafico_raca_trabalho(t, scenario):
    g = t[t.cenario.eq(scenario) & t.perfil_informado].copy()
    labels = [f'{r.grupo} (n={r.n_total})' for r in g.itertuples()]
    fig, ax = plt.subplots(figsize=(11, max(4, .39*len(g)+1.7)))
    left = np.zeros(len(g))
    for st in inter.STATUS:
        ax.barh(labels, g['pct_'+st], left=left, color=inter.COLORS[st], label=inter.LABELS[st])
        left += g['pct_'+st].to_numpy()
    ax.set_xlim(0, 100); ax.invert_yaxis()
    ax.set_xlabel('Percentual dos vínculos de cada grupo (todos os status no denominador)')
    ax.set_title(f'Raça/cor × trabalho | UNIFESP, {scenario.replace("_", "–")}')
    ax.legend(loc='upper center', bbox_to_anchor=(.5, -.13), ncol=4, fontsize=9)
    fig.text(.5, -.015, 'Gráfico de perfis informados; faltantes permanecem na tabela. Descritivo, sem teste de interação.', ha='center', fontsize=9)
    return figura(fig, f'03_raca_trabalho_{scenario}')


def validar(fits, configs, coefs, tests, contrasts, profiles, crossing):
    old = ROOT / 'outputs/ampliacao_estatistica_2026_09/tabelas'
    original = pd.read_csv(old / '05_especificacoes.csv')
    merged = configs.merge(original, on='modelo', suffixes=('', '_anterior'), validate='one_to_one')
    assert merged.amostra_sha256.eq(merged.amostra_sha256_anterior).all()
    assert merged.n.eq(merged.n_anterior).all()
    a, b = fits['M0_comum'][1], fits['M2_ampliado'][1]
    assert set(a.id_aluno) == set(b.id_aluno) and len(a) == len(b) == 1114
    assert a.id_aluno.is_unique and b.id_aluno.is_unique
    assert len(fits['M0_original'][1]) == 1126
    previous = pd.read_csv(old / '09_coeficientes.csv')
    merged = coefs.merge(previous, on=['modelo', 'termo'], suffixes=('', '_anterior'), validate='one_to_one')
    assert len(merged) == len(coefs)
    for c in ['beta', 'OR', 'IC95_inf', 'IC95_sup']:
        np.testing.assert_allclose(merged[c], merged[c+'_anterior'], rtol=1e-8, atol=1e-10)
    global_old = pd.read_csv(old / '10_testes_globais.csv')
    merged = tests.merge(global_old, on=['modelo', 'variavel'], suffixes=('', '_anterior'), validate='one_to_one')
    np.testing.assert_allclose(merged.p_bruto, merged.p, atol=1e-10)
    np.testing.assert_allclose(merged.p_holm, merged.p_holm_anterior, atol=1e-10)
    assert len(contrasts) == 6 and contrasts.tamanho_familia.eq(6).all()
    assert (contrasts.p_holm >= contrasts.p_bruto-1e-12).all()
    assert contrasts[['categoria', 'referencia']].drop_duplicates().shape[0] == 6
    for (name, field), g in profiles.groupby(['amostra', 'variavel']):
        assert g.n_total.sum() == len(fits[name][1])
        assert (g.trabalha + g.nao_trabalha + g.trabalho_ausente).eq(g.n_total).all()
    for scenario, g in crossing.groupby('cenario'):
        expected = inter.preparar().query("instituicao == 'UNIFESP'")
        if scenario == '2014_2021': expected = expected[expected.ano_ingresso.le(2021)]
        assert g.n_total.sum() == len(expected)
        for st in inter.STATUS:
            assert g[st].sum() == expected.status_padronizado.eq(st).sum()
        np.testing.assert_allclose(g[['pct_'+s for s in inter.STATUS]].sum(axis=1), 100)
    return dict(amostra_comum_identica=True, modelos_anteriores_reproduzidos=True,
                contrastes=6, familias_holm={'M0': 3, 'M2': 5, 'pares_raciais': 6},
                denominadores_verificados=True)


def resumo(contrasts, profiles, tests):
    parda = contrasts[(contrasts.categoria == 'Parda') & (contrasts.referencia == 'Branca')].iloc[0]
    race_global = tests[(tests.modelo == 'M2_ampliado') & (tests.variavel == 'C(raca_modelo)')].iloc[0]
    t = profiles[(profiles.amostra == 'M2_ampliado') & (profiles.variavel == 'raca_cor_eda')]
    lines = [
        '# Complemento 08: resultados', '',
        f'- M2: 1.114 vínculos, 391 evasões e 723 conclusões, ingresso 2016–2021.',
        f'- Parda versus branca: OR {parda.OR:.3f}, IC95% pontual {parda.IC95_inf:.3f}–{parda.IC95_sup:.3f}; p bruto {parda.p_bruto:.5f}; Holm sobre seis pares {parda.p_holm:.5f}.',
        f'- Raça/cor como bloco: p de Holm {race_global.p_holm:.5f}. O teste global e os pares não respondem à mesma hipótese.',
        f'- Nenhum contraste racial alcançou 5% após Holm.' if not contrasts.p_holm.lt(.05).any() else '- Consultar todos os contrastes; não selecionar apenas os significativos.',
        '- Amostra comum: 190 trabalham e 924 não trabalham. Original: 194 e 932.',
    ]
    for r in t.itertuples():
        lines.append(f'- {r.categoria}: {r.trabalha}/{r.n_total} trabalham ({r.pct_trabalha_informados:.1f}%).')
    lines += ['', '## Leitura das antigas tabelas 5, 7 e 8', '',
        '- Perfil × status: três instituições, 2014–2024, quatro status e estratificação por coorte.',
        '- M0 original: 1.126 casos, Wald e Holm de três exposições; fica no apêndice do TCC.',
        '- M2: 1.114 casos, apenas evasão/conclusão, ajuste simultâneo e Holm de cinco exposições; fica no corpo.',
        '- A comparação controlada usa M0 comum/M2 nos mesmos 1.114 vínculos e RV nos dois.',
        '- Mudanças de p não medem, isoladamente, mudança da magnitude ou contradição.', '',
        '## Limites', '',
        'Contrastes raciais pós-hoc; IC pontuais. Casos completos e saídas observadas limitam a generalização.',
        'Raça × trabalho é descritivo, sem novo teste de interação. Faltantes são explicitados na tabela.',
        'Grupos pequenos e dados agregados devem ser revisados antes de divulgação pública.', '',
        'Fonte: base integrada e tabelas anteriores verificadas; resultados reproduzidos pelo notebook 08.',
    ]
    text = '\n'.join(lines) + '\n'
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'resumo_resultados_08.md').write_text(text, encoding='utf-8')
    return text
