"""Perfis de evasao: denominadores explicitos e cruzamentos exploratorios."""
from pathlib import Path
import hashlib
import json
import textwrap

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import bct_estatistica as est

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/perfis_interseccoes_07'
SEED = 20260929
SMALL = 20
MISSING = 'Não informado'
STATUS = est.STATUS
COLORS = dict(zip(STATUS, est.eda.CORES_STATUS))
LABELS = dict(zip(STATUS, est.eda.ROTULOS_STATUS))
VARS = {
    'sexo': 'Sexo registrado', 'raca': 'Raça/cor', 'escola': 'Escola de origem',
    'cota': 'Cota', 'idade': 'Idade no ingresso', 'turno': 'Turno',
    'renda': 'Renda familiar', 'trabalho': 'Trabalho',
    'familiar': 'Escolaridade familiar', 'pai': 'Escolaridade do pai',
    'mae': 'Escolaridade da mãe', 'regiao': 'Região de origem',
    'auxilio_alimentacao': 'Auxílio-alimentação',
    'auxilio_transporte': 'Auxílio-transporte', 'auxilio_moradia': 'Auxílio-moradia',
    'bolsa_pesquisa': 'Bolsa de pesquisa',
}
PAIRS = [
    ('sexo', x) for x in ['raca', 'escola', 'cota', 'idade', 'turno', 'renda', 'trabalho', 'familiar']
] + [
    ('raca', 'escola'), ('raca', 'cota'), ('raca', 'renda'), ('raca', 'idade'),
    ('escola', 'cota'), ('escola', 'renda'), ('escola', 'familiar'),
    ('renda', 'trabalho'), ('renda', 'familiar'), ('turno', 'trabalho'),
    ('turno', 'idade'), ('turno', 'renda'), ('turno', 'cota'), ('idade', 'trabalho'),
]
DESCRIPTIVE = [('regiao', 'turno'), ('regiao', 'cota')]
TRIPLES = [('sexo', 'raca', 'escola'), ('sexo', 'raca', 'cota'), ('sexo', 'renda', 'trabalho')]
ORDERS = {
    'sexo': ['Feminino', 'Masculino'], 'raca': ['Branca', 'Parda', 'Preta', 'Negra (categoria original)', 'Amarela', 'Indígena'],
    'escola': ['Particular', 'Pública', 'Mista/parcial', 'Outra categoria'],
    'cota': ['Não', 'Sim'], 'idade': ['Até 19', '20–24', '25–29', '30 ou mais'],
    'turno': ['Integral', 'Noturno'], 'renda': ['Até 3 SM', 'Mais de 3 a 6 SM', 'Mais de 6 SM'],
    'trabalho': ['Não trabalha', 'Trabalha'],
    'familiar': ['Abaixo de médio completo', 'Médio completo', 'Superior incompleto', 'Superior completo/pós'],
}
REFS = {'sexo': 'Masculino', 'raca': 'Branca', 'escola': 'Particular', 'cota': 'Não',
        'idade': 'Até 19', 'turno': 'Integral', 'renda': 'Mais de 6 SM',
        'trabalho': 'Não trabalha', 'familiar': 'Superior completo/pós',
        'pai': 'Superior completo ou pós', 'mae': 'Superior completo ou pós'}
TABLE5 = {'sexo': 'Sexo registrado', 'raca': 'Raça/cor', 'escola': 'Escola de origem',
          'cota': 'Cota (indicador consistente)', 'idade': 'Idade no ingresso', 'turno': 'Turno'}


def save(d, name):
    (OUT / 'tabelas').mkdir(parents=True, exist_ok=True)
    d.to_csv(OUT / 'tabelas' / f'{name}.csv', index=False, encoding='utf-8-sig')
    return d


def preparar():
    b = est.preparar()
    b.loc[b.instituicao.eq('UNIFESP') & ~est.eda.informado(b.tipo_cota), 'cota_auditada'] = pd.NA
    sources = {'sexo': 'sexo_eda', 'raca': 'raca_cor_eda', 'escola': 'escola_eda',
               'cota': 'cota_auditada', 'idade': 'idade_faixa', 'turno': 'turno_auditado', 'regiao': 'regiao_origem'}
    for new, old in sources.items():
        b[new] = est.socio.limpar(b[old])
    b['escola'] = b.escola.replace({'Integralmente particular (com/sem bolsa)': 'Particular',
                                   'Integralmente pública': 'Pública', 'Trajetória mista/parcial': 'Mista/parcial'})
    b['turno'] = b.turno.str.capitalize()
    for c in ['renda', 'trabalho', 'familiar', 'pai', 'mae']:
        b[c] = pd.Series(pd.NA, index=b.index, dtype='string')
    u = est.preparar_unifesp(b)
    income = est.socio.limpar(u.faixa_renda_familiar).map(est.eda.normalizar)
    middle = [est.eda.normalizar(f'Mais de {i} a {i+1} salários mínimos') for i in range(3, 6)]
    u['renda'] = pd.Series(pd.NA, index=u.index, dtype='string')
    u.loc[u.renda_baixa.eq(1), 'renda'] = 'Até 3 SM'
    u.loc[u.renda_baixa.eq(0), 'renda'] = 'Mais de 6 SM'
    u.loc[income.isin(middle), 'renda'] = 'Mais de 3 a 6 SM'
    b.loc[u.index, 'renda'] = u.renda
    b.loc[u.index, 'trabalho'] = u.trabalha_bin.map({0.: 'Não trabalha', 1.: 'Trabalha'}).astype('string')
    levels = {'Abaixo de médio completo': 0, 'Médio completo': 1, 'Superior incompleto': 2, 'Superior completo ou pós': 3}
    parents = pd.DataFrame({c: est.socio.limpar(u[c]).map(est.socio.escolaridade).map(levels)
                            for c in ['escolaridade_pai', 'escolaridade_mae']})
    highest = parents.max(axis=1).where(parents.notna().all(axis=1) | parents.eq(3).any(axis=1))
    b.loc[u.index, 'familiar'] = highest.map(dict(enumerate(ORDERS['familiar']))).astype('string')
    for new, old in [('pai', 'escolaridade_pai'), ('mae', 'escolaridade_mae')]:
        b.loc[u.index, new] = est.socio.limpar(u[old]).map(est.socio.escolaridade).astype('string')
    return b


def cenarios(b):
    yield '2014_2024', b
    yield '2014_2021', b[b.ano_ingresso.le(2021)].copy()
    u = b[b.instituicao.eq('UNIFAL')].copy()
    provisional = u.situacao_original.map(est.eda.normalizar).isin(['PROCESSO_DESLIGAMENTO', 'APTO_COLACAO_GRAU'])
    u.loc[provisional, 'status_padronizado'] = 'ambigua'
    yield 'unifal_conservador_2014_2024', u


def ordem(s, variable):
    values = list(s)
    known = [x for x in ORDERS.get(variable, []) if x in values]
    return known + sorted(x for x in values if x not in known and x != MISSING) + ([MISSING] if MISSING in values else [])


def resumo_grupos(d, fields):
    z = d.copy()
    for c in fields:
        z[c] = z[c].astype('string').fillna(MISSING)
    counts = z.groupby(fields + ['status_padronizado'], observed=True).size().unstack(fill_value=0).reindex(columns=STATUS, fill_value=0)
    t = counts.reset_index()
    t['n_total'] = t[STATUS].sum(axis=1)
    for st in STATUS:
        t['pct_' + st] = 100 * t[st] / t.n_total
    t['n_saidas'] = t.evasao + t.conclusao
    t['pct_evasao_entre_saidas'] = 100 * t.evasao / t.n_saidas.replace(0, np.nan)
    lo, hi = est.proportion_confint(t.evasao, t.n_total, method='wilson')
    t['ic95_inf'], t['ic95_sup'] = 100 * lo, 100 * hi
    t['perfil_informado'] = ~t[fields].eq(MISSING).any(axis=1)
    t['grupo_pequeno'] = t.n_total.lt(SMALL)
    t['grupo'] = t[fields].agg(' / '.join, axis=1)
    return t


def descritivas(b):
    rows, composition, coverage, recoding = [], [], [], []
    for scenario, d in cenarios(b):
        for ies, g in d.groupby('instituicao', sort=False):
            for c, label in VARS.items():
                s = g[c]
                coverage.append(dict(cenario=scenario, instituicao=ies, variavel=c, rotulo=label,
                    n_total=len(g), n_informado=int(s.notna().sum()), pct_informado=100*s.notna().mean(),
                    evasoes=int(g.status_padronizado.eq('evasao').sum()),
                    evasoes_com_perfil=int((s.notna() & g.status_padronizado.eq('evasao')).sum())))
                for cohort, h in [('Todas', g), *list(g.groupby('ano_ingresso', sort=True))]:
                    t = resumo_grupos(h, [c]).rename(columns={c: 'categoria'})
                    t['cenario'], t['instituicao'], t['coorte'], t['variavel'] = scenario, ies, str(cohort), c
                    ref = REFS.get(c)
                    if c == 'regiao':
                        ref = 'Nordeste' if ies == 'UFRN' else 'Sudeste'
                    ref_pct = t.loc[t.categoria.eq(ref), 'pct_evasao']
                    t['referencia'] = ref
                    t['diferenca_pp_referencia'] = t.pct_evasao - (ref_pct.iloc[0] if len(ref_pct) else np.nan)
                    rows.append(t)
                t = resumo_grupos(g, [c]).rename(columns={c: 'categoria'})
                den = int(g.status_padronizado.eq('evasao').sum())
                t['n_evadidos_total'] = den
                t['pct_dos_evadidos'] = 100 * t.evasao / den if den else np.nan
                t['cenario'], t['instituicao'], t['variavel'] = scenario, ies, c
                composition.append(t[['cenario', 'instituicao', 'variavel', 'categoria', 'evasao', 'n_evadidos_total', 'pct_dos_evadidos']])
    for source, target in [('faixa_renda_familiar', 'renda'), ('trabalha', 'trabalho'),
                            ('raca_cor', 'raca'), ('tipo_escola_em', 'escola'), ('tipo_cota', 'cota')]:
        t = b.groupby(['instituicao', source, target], dropna=False).size().reset_index(name='n')
        t = t.rename(columns={source: 'original', target: 'recodificado'})
        t['campo_origem'], t['variavel'] = source, target
        recoding.append(t)
    return {
        'perfis': save(pd.concat(rows, ignore_index=True), '02_status_por_perfil_coorte'),
        'composicao': save(pd.concat(composition, ignore_index=True), '03_composicao_todos_evadidos'),
        'cobertura': save(pd.DataFrame(coverage), '01_cobertura'),
        'recodificacoes': save(pd.concat(recoding, ignore_index=True), '00_recodificacoes'),
    }


def renda_saidas(b):
    rows, loss = [], []
    for scenario, d in cenarios(b):
        if scenario.startswith('unifal'):
            continue
        g = d[d.instituicao.eq('UNIFESP')]
        for st, h in g.groupby('status_padronizado'):
            loss.append(dict(cenario=scenario, status=st, n_total=len(h), n_renda_informada=int(h.renda.notna().sum()),
                             n_renda_ausente=int(h.renda.isna().sum()), pct_renda_informada=100*h.renda.notna().mean()))
        h = g[g.status_padronizado.isin(['evasao', 'conclusao']) & g.renda.notna()]
        t = resumo_grupos(h, ['renda'])
        t['cenario'], t['instituicao'] = scenario, 'UNIFESP'
        rows.append(t)
    return save(pd.concat(rows, ignore_index=True), '04_renda_entre_saidas'), save(pd.DataFrame(loss), '05_cobertura_renda_por_status')


def interseccoes(b, simulacoes=est.B):
    rows, cohort_rows, coverage, tests, catalog = [], [], [], [], []
    combos = [(c, True) for c in PAIRS] + [(c, False) for c in DESCRIPTIVE + TRIPLES]
    for scenario, d in cenarios(b):
        for ies, g in d.groupby('instituicao', sort=False):
            for fields, inferential in combos:
                key = '__'.join(fields)
                available = all(g[c].notna().any() for c in fields)
                catalog.append(dict(cenario=scenario, instituicao=ies, cruzamento=key,
                    descricao=' × '.join(VARS[c] for c in fields), disponivel=available,
                    previsto_teste=inferential, motivo='' if available else 'Variável sem informação na instituição/recorte'))
                if not available:
                    continue
                complete = g[list(fields)].notna().all(axis=1)
                h = g[complete].copy()
                for st, gg in g.groupby('status_padronizado'):
                    coverage.append(dict(cenario=scenario, instituicao=ies, cruzamento=key, status=st,
                        n_total=len(gg), n_completo=int(complete.loc[gg.index].sum()),
                        n_incompleto=int((~complete.loc[gg.index]).sum()),
                        pct_completo=100*complete.loc[gg.index].mean()))
                t = resumo_grupos(g, list(fields))
                t['cenario'], t['instituicao'], t['cruzamento'] = scenario, ies, key
                t['n_universo_ies'], t['n_perfil_completo'] = len(g), len(h)
                # Separate factor columns survive the export, even for missing combinations.
                rows.append(t)
                for year, gg in g.groupby('ano_ingresso'):
                    tt = resumo_grupos(gg, list(fields))
                    tt['cenario'], tt['instituicao'], tt['cruzamento'], tt['coorte'] = scenario, ies, key, int(year)
                    cohort_rows.append(tt)
                if inferential:
                    h['grupo_conjunto'] = h[list(fields)].astype('string').agg(' / '.join, axis=1)
                    h['evasao_observada'] = h.status_padronizado.eq('evasao').astype(int)
                    seed = int(hashlib.sha256(f'{SEED}:{scenario}:{ies}:{key}'.encode()).hexdigest()[:8], 16)
                    test = est.teste_estratificado(h, 'grupo_conjunto', y='evasao_observada', simulacoes=simulacoes, seed=seed)
                    tests.append(dict(cenario=scenario, instituicao=ies, cruzamento=key, seed=seed,
                        simulacoes=simulacoes, n_grupos=h.grupo_conjunto.nunique(),
                        grupos_n_menor20=int(t.loc[t.perfil_informado, 'grupo_pequeno'].sum()), **test))
    test = est.holm(pd.DataFrame(tests), ['cenario', 'instituicao'])
    test['familia_n_testes'] = test.groupby(['cenario', 'instituicao']).p_mc.transform('count')
    test['evidencia_global_holm'] = test.p_holm.lt(.05)
    return {
        'grupos': save(pd.concat(rows, ignore_index=True), '07_interseccoes_grupos'),
        'coortes': save(pd.concat(cohort_rows, ignore_index=True), '08_interseccoes_por_coorte'),
        'cobertura': save(pd.DataFrame(coverage), '09_cobertura_interseccoes_por_status'),
        'testes': save(test, '10_testes_globais_interseccoes'),
        'catalogo': save(pd.DataFrame(catalog), '06_catalogo_interseccoes'),
    }


def universos_perfis(descr, crossing):
    cols = ['cenario', 'instituicao', 'perfil', 'grupo', 'n_total', *STATUS,
            'pct_evasao', 'ic95_inf', 'ic95_sup', 'perfil_informado', 'grupo_pequeno']
    individual = descr['perfis'].query("coorte == 'Todas'").rename(columns={'variavel': 'perfil'})
    joint = crossing['grupos'].rename(columns={'cruzamento': 'perfil'})
    t = pd.concat([individual[cols].assign(tipo='individual'),
                   joint[cols].assign(tipo='intersecao')], ignore_index=True)
    den = descr['composicao'][['cenario', 'instituicao', 'n_evadidos_total']].drop_duplicates()
    t = t.merge(den, on=['cenario', 'instituicao'], validate='many_to_one')
    t['pct_dos_evadidos'] = 100*t.evasao/t.n_evadidos_total.replace(0, np.nan)
    t['formula_proporcao_no_grupo'] = t.evasao.astype(str)+' / '+t.n_total.astype(str)
    return save(t, '11_universos_e_proporcoes_perfis')


def tabela5(perfis):
    previous = pd.read_csv(ROOT / 'outputs/ampliacao_estatistica_2026_09/tabelas/15_testes_perfis_revisados.csv')
    t = perfis[perfis.cenario.eq('2014_2024') & perfis.coorte.eq('Todas') & perfis.variavel.isin(TABLE5)].copy()
    t['rotulo_teste'] = t.variavel.map(TABLE5)
    t = t.merge(previous[['instituicao', 'variavel', 'n_testado', 'p_holm', 'v_cramer_agrupado']],
                left_on=['instituicao', 'rotulo_teste'], right_on=['instituicao', 'variavel'],
                how='left', suffixes=('', '_anterior'), validate='many_to_one')
    t['escopo_p'] = 'Teste anterior: quatro status, por coorte; não teste específico deste contraste de evasão'
    return save(t, '12_direcao_tabela_perfis')


def savefig(fig, name):
    (OUT / 'figuras').mkdir(parents=True, exist_ok=True)
    for ext in ['png', 'pdf']:
        fig.savefig(OUT / 'figuras' / f'{name}.{ext}', dpi=150, bbox_inches='tight', facecolor='white')
    return fig


def grafico_renda(renda, perfis):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), layout='constrained')
    for ax, scenario in zip(axes, ['2014_2024', '2014_2021']):
        t = renda[renda.cenario.eq(scenario)].set_index('renda').reindex(ORDERS['renda'])
        y = np.arange(len(t))
        ax.barh(y, t.pct_evasao, color=COLORS['evasao'], label='Evasão')
        ax.barh(y, t.pct_conclusao, left=t.pct_evasao, color=COLORS['conclusao'], label='Conclusão')
        for i, r in enumerate(t.itertuples()):
            ax.text(r.pct_evasao/2, i, f'{r.pct_evasao:.1f}%', ha='center', va='center', color='white')
            ax.text(r.pct_evasao+r.pct_conclusao/2, i, f'{r.pct_conclusao:.1f}%', ha='center', va='center', color='white')
        ax.set_yticks(y, [f'{r.Index}\n(n={r.n_total})' for r in t.itertuples()])
        ax.invert_yaxis(); ax.set_xlim(0, 100); ax.xaxis.set_major_formatter(PercentFormatter(100))
        ax.set_title('Ingresso ' + scenario.replace('_', '–')); ax.set_xlabel('% das saídas com renda informada')
    axes[0].legend(loc='lower center', bbox_to_anchor=(.5, -0.33), ncol=2)
    fig.suptitle('UNIFESP: renda familiar entre evasão e conclusão\nSem censurados, ambíguos ou renda ausente', fontsize=13)
    savefig(fig, '01_renda_entre_saidas')
    d = perfis[perfis.instituicao.eq('UNIFESP') & perfis.variavel.eq('renda') & perfis.coorte.eq('Todas') & perfis.cenario.eq('2014_2024')]
    fig2, ax = plt.subplots(figsize=(10, 4.7), layout='constrained')
    d = d.set_index('categoria').loc[ordem(d.categoria, 'renda')]
    left = np.zeros(len(d)); y = np.arange(len(d))
    for st in STATUS:
        ax.barh(y, d['pct_' + st], left=left, color=COLORS[st], label=LABELS[st])
        left += d['pct_' + st].to_numpy()
    ax.set_yticks(y, [f'{r.Index} (n={r.n_total})' for r in d.itertuples()])
    ax.invert_yaxis(); ax.set_xlim(0, 100); ax.xaxis.set_major_formatter(PercentFormatter(100))
    ax.set_xlabel('% de todos os vínculos de cada faixa, ingresso 2014–2024')
    ax.set_title('UNIFESP: renda e todos os status observados')
    ax.legend(loc='upper center', bbox_to_anchor=(.5, -.17), ncol=4)
    savefig(fig2, '02_renda_todos_status')
    return fig, fig2


def grafico_composicao(composition, ies):
    d = composition[composition.instituicao.eq(ies) & composition.cenario.eq('2014_2024')]
    fields = [c for c in VARS if d[d.variavel.eq(c)].categoria.ne(MISSING).any()]
    # Aid records are historical, so their panels are clearly separated from entry profiles.
    fig, axes = plt.subplots(int(np.ceil(len(fields)/3)), 3, figsize=(16, 3.5*int(np.ceil(len(fields)/3))), squeeze=False, layout='constrained')
    for ax, c in zip(axes.flat, fields):
        g = d[d.variavel.eq(c)].set_index('categoria')
        g = g.loc[ordem(g.index, c)]
        ax.barh(np.arange(len(g)), g.pct_dos_evadidos, color=['#999999' if x == MISSING else '#4c7caa' for x in g.index])
        for i, r in enumerate(g.itertuples()):
            ax.text(r.pct_dos_evadidos+1, i, f'{r.evasao} ({r.pct_dos_evadidos:.1f}%)', va='center', fontsize=8)
        ax.set_yticks(np.arange(len(g)), [textwrap.fill(x, 21) for x in g.index], fontsize=8)
        ax.invert_yaxis(); ax.set_xlim(0, 125); ax.set_xticks([0, 50, 100]); ax.xaxis.set_major_formatter(PercentFormatter(100))
        ax.set_title(VARS[c] + (' (registro histórico)' if c.startswith(('auxilio', 'bolsa')) else ''), fontsize=11)
    for ax in list(axes.flat)[len(fields):]:
        ax.set_visible(False)
    total = int(d.n_evadidos_total.iloc[0])
    fig.suptitle(f'{ies}: composição de TODOS os {total:,} evadidos observados\nIngresso 2014–2024; cada painel tem o mesmo denominador; ausência mantida', fontsize=14)
    return savefig(fig, '03_composicao_' + ies.lower())


def grafico_cruzamento(groups, ies, key):
    fields = key.split('__')
    fig, axes = plt.subplots(1, 2, figsize=(14, 7), layout='constrained')
    for ax, scenario in zip(axes, ['2014_2024', '2014_2021']):
        d = groups[groups.instituicao.eq(ies) & groups.cruzamento.eq(key) & groups.cenario.eq(scenario) & groups.perfil_informado].copy()
        if d.empty:
            ax.set_visible(False); continue
        omitted = max(0, len(d)-16)
        if omitted:
            d = d.sort_values(['n_total', 'grupo'], ascending=[False, True]).head(16)
        d = d.sort_values('grupo')
        y = np.arange(len(d))
        for i, r in enumerate(d.itertuples()):
            errors = np.array([[r.pct_evasao-r.ic95_inf], [r.ic95_sup-r.pct_evasao]])
            assert errors.min() > -1e-9, 'Intervalo incompatível com a estimativa'
            # Wilson at 0/100% may differ by a floating-point rounding unit.
            ax.errorbar(r.pct_evasao, i, xerr=np.maximum(errors, 0),
                        fmt='o', color='#999999' if r.grupo_pequeno else '#26705b', capsize=3, markersize=5)
            ax.text(104, i, f'{r.evasao}/{r.n_total}', va='center', fontsize=8)
        ax.set_yticks(y, [textwrap.fill(r.grupo, 31) + (' *' if r.grupo_pequeno else '') for r in d.itertuples()], fontsize=8)
        ax.set_xlim(-2, 133); ax.set_xticks([0, 25, 50, 75, 100]); ax.xaxis.set_major_formatter(PercentFormatter(100))
        ax.invert_yaxis(); ax.grid(axis='x', alpha=.18)
        ax.set_title(scenario.replace('_', '–') + (f'\n16 maiores grupos; {omitted} na tabela completa' if omitted else ''))
        ax.set_xlabel('Evasão observada no grupo (%)\nÀ direita: evadidos / todos do grupo')
    fig.suptitle(f"{ies}: {' × '.join(VARS[c] for c in fields)}\nIC95% pontual; * n<20; apenas perfis informados; acompanhamento desigual", fontsize=12)
    return savefig(fig, f'04_{ies.lower()}_{key}')


def grafico_perfis(perfis, ies):
    d = perfis[perfis.instituicao.eq(ies) & perfis.coorte.eq('Todas') & perfis.cenario.eq('2014_2024') & perfis.perfil_informado]
    fields = [c for c in TABLE5 if d.variavel.eq(c).any()]
    fig, axes = plt.subplots(int(np.ceil(len(fields)/2)), 2, figsize=(13, 3.8*int(np.ceil(len(fields)/2))), squeeze=False, layout='constrained')
    for ax, c in zip(axes.flat, fields):
        t = d[d.variavel.eq(c)].set_index('categoria')
        t = t.loc[ordem(t.index, c)]
        y = np.arange(len(t))
        ax.barh(y, t.pct_evasao, color='#4c7caa')
        for i, r in enumerate(t.itertuples()):
            ax.text(r.pct_evasao+1, i, f'{r.pct_evasao:.1f}% ({r.evasao}/{r.n_total})', va='center', fontsize=8)
        ax.set_yticks(y, [textwrap.fill(x, 22) for x in t.index], fontsize=9)
        ax.invert_yaxis(); ax.set_xlim(0, 133); ax.set_xticks([0, 50, 100]); ax.xaxis.set_major_formatter(PercentFormatter(100))
        ax.set_title(VARS[c]); ax.set_xlabel('Evasão / todos os vínculos da categoria')
    for ax in list(axes.flat)[len(fields):]:
        ax.set_visible(False)
    fig.suptitle(f'{ies}: direção das proporções observadas, ingresso 2014–2024\nApenas perfis informados; diferenças brutas, sem ajuste por coorte', fontsize=13)
    return savefig(fig, '05_direcao_perfis_' + ies.lower())


def resumo_texto(descr, renda, crossing, universos):
    perfis = descr['perfis']
    lines = ['# Perfis e intersecções da evasão', '',
             'Ingresso 2014–2024, por vínculo/instituição. Percentuais de status observado, não riscos em prazo comum.',
             'As contagens principais incluem todos os evadidos; a análise por perfil depende da informação disponível.', '',
             '## Direção das diferenças da tabela de perfis', '',
             'Diferenças abaixo são brutas. O p anterior avalia os quatro status por coorte, não cada contraste isolado de evasão.']
    direction = tabela5(perfis)
    previous = direction.drop_duplicates(['instituicao', 'variavel']).set_index(['instituicao', 'variavel'])
    for ies in est.eda.IES:
        lines += ['', '### ' + ies]
        for c in TABLE5:
            d = direction[direction.instituicao.eq(ies) & direction.variavel.eq(c) & direction.perfil_informado]
            if d.empty:
                lines.append(f'- {VARS[c]}: sem informação utilizável.'); continue
            vals = '; '.join(f'{r.categoria}: {r.evasao}/{r.n_total} ({r.pct_evasao:.1f}%)' for r in d.itertuples())
            pv = previous.loc[(ies, c), 'p_holm']
            ptext = '<0,001' if pv < .001 else f'{pv:.4f}' if pd.notna(pv) else 'não testável'
            ref = REFS[c]
            differences = '; '.join(f'{r.categoria} versus {ref}: {r.diferenca_pp_referencia:+.1f} p.p.'
                for r in d.itertuples() if r.categoria != ref and pd.notna(r.diferenca_pp_referencia))
            lines.append(f'- **{VARS[c]}:** {vals}. {differences}. p de Holm anterior: {ptext}.')
    lines += ['', '## Renda entre saídas da UNIFESP', '']
    for scenario, g in renda.groupby('cenario'):
        lines.append('- ' + scenario.replace('_', '–') + ': ' + '; '.join(
            f'{r.renda}: {r.evasao} evasões / {r.n_total} saídas ({r.pct_evasao:.1f}%)' for r in g.itertuples()) + '.')
    lines += ['', '## Universo e proporção para todos os perfis', '',
              'A anotação sobre mulheres negras era um exemplo de denominador, não um recorte prioritário.',
              'A tabela 11 inclui todos os perfis individuais e cruzamentos: n_total é o universo de vínculos '
              'observados no grupo; evasao é o numerador; pct_evasao é a proporção nesse universo. '
              'pct_dos_evadidos usa outro denominador: todos os evadidos da instituição/cenário.',
              'Não se somam linhas de cruzamentos diferentes, pois os mesmos vínculos reaparecem.',
              f'Foram tabuladas {len(universos)} linhas de perfis e cenários, não pessoas distintas.',
              '', 'A UNIFAL não fornece sexo/raça integrados. A categoria Negra da UFRN não foi convertida em Preta.',
              '', '## Todos os testes de intersecção', '',
              'O teste global avalia diferenças entre grupos conjuntos, não interação estatística nem um grupo isolado. '
              'Holm abrange os pares testáveis de cada instituição/cenário. Não selecionar a sensibilidade mais favorável.', '']
    for r in crossing['testes'].itertuples():
        pv = '<0,001' if r.p_holm < .001 else f'{r.p_holm:.4f}'
        lines.append(f'- {r.instituicao}, {r.cenario}, {r.cruzamento}: p de Holm {pv}; '
                     f'n testado={r.n_testado}; grupos n<20={r.grupos_n_menor20}.')
    lines += ['', '## Limitações', '',
              '- Informação ausente é mostrada na composição e nas tabelas, mas excluída do teste que exige aquele perfil.',
              '- Questionários vinculados não são uma amostra aleatória; renda ausente entre evadidos limita a interpretação.',
              '- Acompanhamento e classificação administrativa diferem. O cenário de coortes antigas não equaliza tempo.',
              '- Na UNIFAL, PROCESSO_DESLIGAMENTO e APTO_COLACAO_GRAU têm sensibilidade explícita.',
              '- Cruzamentos triplos são descritivos. Grupos pequenos não sustentam conclusões isoladas nem divulgação irrestrita.',
              '- Significância dos grupos conjuntos pode refletir apenas sexo, idade ou outro fator; não prova interação.']
    text = '\n'.join(lines)
    (OUT / 'resumo_resultados_07.md').write_text(text, encoding='utf-8')
    return text, direction


def validar(b, descr, crossing, renda):
    comp = descr['composicao']
    sums = comp.groupby(['cenario', 'instituicao', 'variavel']).agg(n=('evasao', 'sum'), den=('n_evadidos_total', 'first'), pct=('pct_dos_evadidos', 'sum'))
    assert sums.n.eq(sums.den).all()
    assert np.allclose(sums.pct, 100)
    profiles = descr['perfis']
    assert profiles[STATUS].sum(axis=1).eq(profiles.n_total).all()
    assert np.allclose(profiles.pct_evasao, 100*profiles.evasao/profiles.n_total)
    assert profiles.ic95_inf.le(profiles.pct_evasao+1e-10).all()
    assert profiles.ic95_sup.ge(profiles.pct_evasao-1e-10).all()
    assert np.allclose(renda.pct_evasao+renda.pct_conclusao, 100)
    for scenario, d in cenarios(b):
        for ies, g in d.groupby('instituicao'):
            t = crossing['grupos']
            t = t[t.cenario.eq(scenario) & t.instituicao.eq(ies)]
            assert t.groupby('cruzamento').n_total.sum().eq(len(g)).all()
            assert t.groupby('cruzamento').evasao.sum().eq(g.status_padronizado.eq('evasao').sum()).all()
    tests = crossing['testes']
    assert tests.p_holm.dropna().between(0, 1).all()
    assert (tests.p_holm.dropna() >= tests.p_mc.dropna()-1e-12).all()
    assert not tests.cruzamento.isin(['__'.join(x) for x in TRIPLES+DESCRIPTIVE]).any()
    assert len(PAIRS) == 22 and len(set(PAIRS)) == 22
    return {'totais_conciliados': True, 'pares_candidatos': len(PAIRS), 'testes_executados': int(tests.p_mc.notna().sum()),
            'grau_de_observacao': 'vinculo por instituicao', 'base_mae_sha256': hashlib.sha256(est.eda.FONTE.read_bytes()).hexdigest()}
