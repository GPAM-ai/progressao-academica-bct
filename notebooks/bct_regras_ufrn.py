"""Regras retrospectivas UFRN: mesmos vinculos, dois blocos e verificacao temporal."""
from pathlib import Path
from time import perf_counter
import hashlib
import itertools
import json
import platform
import sys
import unicodedata

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / '.deps_regras'))
import mlxtend
from mlxtend.frequent_patterns import apriori, fpgrowth, association_rules
from mlxtend.preprocessing import TransactionEncoder

SOURCE = ROOT / 'dados_processados/ml_evasao_ufrn_17/base_ml_ufrn_restrita.csv.gz'
SOURCE_SHA = '1e2d8f14ae8d9f23e7924b68ea9d210ecee59f4dae0e259c90305357385cbb1b'
OUT = ROOT / 'outputs/regras_associacao_ufrn_20261031'
PROTOCOL = ROOT / 'docs/PROTOCOLO_regras_ufrn_20261031.md'
PROFILE = ['sexo', 'raca', 'cotista', 'idade', 'forma_ingresso']
ACADEMIC = ['media', 'reprovacoes', 'reprovacao_falta']
BLOCKS = {'perfil': PROFILE, 'perfil_academico': PROFILE + ACADEMIC}
TARGETS = ['evasao', 'conclusao']
MIN_SUPPORT, MAIN_SUPPORT, MAX_LEN = .01, .02, 4
MIN_A, MIN_AY, MIN_LIFT = 50, 20, 1.20
EPS = 1e-12
RULE_COLUMNS = ['regra_id', 'antecedentes', 'desfecho', 'n_itens', 'N', 'n_antecedente',
                'n_conjunto', 'suporte', 'confianca', 'prevalencia', 'lift', 'diferenca_pp',
                'ic_inferior', 'ic_superior', 'esperado_coortes', 'razao_observado_esperado']


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(frame, name):
    (OUT / 'tabelas').mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUT / 'tabelas' / f'{name}.csv', index=False,
                 encoding='utf-8-sig', float_format='%.12g')
    return frame


def normal(value):
    if pd.isna(value):
        return pd.NA
    text = ''.join(c for c in unicodedata.normalize('NFKD', str(value))
                   if not unicodedata.combining(c)).strip().upper()
    if text in {'', 'NAN', 'NA', 'NAO INFORMADO', 'NAO DECLARADO', 'NULL'}:
        return pd.NA
    return text


def categorizar(raw):
    d = raw.copy()
    for col in ['sexo', 'raca', 'cotista', 'forma_ingresso']:
        d[col] = d[col].map(normal)
    d['sexo'] = d.sexo.map({'M': 'Homem', 'F': 'Mulher'})
    d['cotista'] = d.cotista.map({'SIM': 'Sim', 'NAO': 'Nao'})
    d['idade'] = pd.cut(d.idade_ingresso, [-np.inf, 19, 24, 29, np.inf],
                        labels=['Ate 19', '20-24', '25-29', '30+']).astype('string')
    d['media'] = pd.cut(d.media_notas, [0, 3, 5, 7, np.inf], right=False,
                        labels=['0 a <3', '3 a <5', '5 a <7', '7 a 10']).astype('string')
    p = d.proporcao_reprovacoes
    d['reprovacoes'] = pd.Series(pd.NA, index=d.index, dtype='string')
    for mask, label in [(p.eq(0), '0%'), (p.gt(0) & p.lt(.5), '>0% a <50%'),
                        (p.ge(.5) & p.lt(1), '50% a <100%'), (p.eq(1), '100%')]:
        d.loc[mask, 'reprovacoes'] = label
    d['reprovacao_falta'] = d.proporcao_reprovacoes_faltas.map(
        lambda x: pd.NA if pd.isna(x) else ('Alguma' if x > 0 else 'Nenhuma'))
    d['desfecho'] = d.alvo.map({1: 'evasao', 0: 'conclusao'})
    return d


def preparar():
    if sha(SOURCE) != SOURCE_SHA:
        raise ValueError('A fonte mudou: revise o protocolo antes de substituir resultados.')
    raw = pd.read_csv(SOURCE, low_memory=False)
    assert len(raw) == 6685 and raw.id_discente.is_unique
    assert raw.ano_ingresso.between(2014, 2019).all()
    assert raw.curso.map(normal).eq('CIENCIAS E TECNOLOGIA').all()
    status = raw.status.map(normal)
    assert status.isin(['CANCELADO', 'CONCLUIDO', 'FORMADO']).all()
    assert (status.eq('CANCELADO').astype(int) == raw.alvo).all()
    assert raw.media_notas.between(0, 10).all()
    assert raw.idade_ingresso.between(14, 90).all()
    assert raw.proporcao_reprovacoes.between(0, 1).all()
    assert raw.proporcao_reprovacoes_faltas.between(0, 1).all()
    d = categorizar(raw)
    keep = d[PROFILE + ACADEMIC].notna().all(axis=1)
    assert keep.sum() == 6340
    assert keep.equals(d[PROFILE].notna().all(axis=1)), 'Blocos com amostras diferentes'
    missing = pd.DataFrame([{'variavel': c, 'n_base': len(d), 'ausentes': int(d[c].isna().sum()),
        'percentual_ausente': 100*d[c].isna().mean(),
        'incluida': c in PROFILE + ACADEMIC} for c in [*PROFILE, *ACADEMIC, 'escola', 'renda_num']])
    retention = d.assign(incluido=keep).groupby(['ano_ingresso', 'desfecho']).agg(
        n_base=('incluido', 'size'), incluidos=('incluido', 'sum')).reset_index()
    retention['excluidos'] = retention.n_base - retention.incluidos
    retention['percentual_retido'] = 100*retention.incluidos/retention.n_base
    save(missing, '01_cobertura_variaveis')
    save(retention, '02_retencao_por_coorte_desfecho')
    d = d.loc[keep, ['id_discente', 'ano_ingresso', 'desfecho', *PROFILE, *ACADEMIC]].copy()
    d = d.sort_values('id_discente').reset_index(drop=True)
    groups = []
    for name, part in recortes(d).items():
        for target in TARGETS:
            n = int(part.desfecho.eq(target).sum())
            groups.append(dict(recorte=name, anos=f'{part.ano_ingresso.min()}-{part.ano_ingresso.max()}',
                               N=len(part), desfecho=target, n=n, prevalencia=n/len(part),
                               lift_maximo=1/(n/len(part))))
    save(pd.DataFrame(groups), '03_amostra_recortes')
    return d, missing, retention, pd.DataFrame(groups)


def recortes(d):
    parts = {'principal': d, 'descoberta': d.loc[d.ano_ingresso.le(2017)],
             'verificacao': d.loc[d.ano_ingresso.ge(2018)]}
    assert set(parts['descoberta'].id_discente).isdisjoint(parts['verificacao'].id_discente)
    assert len(parts['descoberta']) + len(parts['verificacao']) == len(d)
    return parts


def transacoes(d, fields):
    assert 'escola' not in fields and 'desfecho' not in fields
    assert d[fields + ['desfecho']].notna().all().all()
    rows = [[f'{c}={r[c]}' for c in fields] + [f'desfecho={r["desfecho"]}']
            for r in d.to_dict('records')]
    encoder = TransactionEncoder()
    values = encoder.fit_transform(rows)
    x = pd.DataFrame(values, columns=encoder.columns_)
    assert x.sum(axis=1).eq(len(fields) + 1).all()
    return x


def identidade(items, target):
    return hashlib.sha256(json.dumps([sorted(items), target]).encode()).hexdigest()[:16]


def metricas(d, x, items, target):
    items = sorted(items)
    assert 1 <= len(items) <= 3 and all(not i.startswith('desfecho=') for i in items)
    assert len({i.split('=', 1)[0] for i in items}) == len(items)
    mask = np.ones(len(d), dtype=bool)
    for item in items:
        mask &= x[item].to_numpy() if item in x else np.zeros(len(d), dtype=bool)
    y = d.desfecho.eq(target).to_numpy()
    N, a, ay = len(d), int(mask.sum()), int((mask & y).sum())
    prev = float(y.mean())
    conf = ay/a if a else np.nan
    lo, hi = binomtest(ay, a).proportion_ci(method='wilson') if a else (np.nan, np.nan)
    years = d.ano_ingresso.to_numpy()
    expected = sum(int((mask & (years == year)).sum()) * y[years == year].mean()
                   for year in np.unique(years))
    return dict(regra_id=identidade(items, target), antecedentes=json.dumps(items, ensure_ascii=False),
        desfecho=target, n_itens=len(items), N=N, n_antecedente=a, n_conjunto=ay, suporte=ay/N,
        confianca=conf, prevalencia=prev, lift=conf/prev if prev else np.nan,
        diferenca_pp=100*(conf-prev), ic_inferior=lo, ic_superior=hi,
        esperado_coortes=expected, razao_observado_esperado=ay/expected if expected else np.nan)


def qualifica(frame, support=MAIN_SUPPORT):
    return (frame.suporte.ge(support-EPS) & frame.n_antecedente.ge(MIN_A)
            & frame.n_conjunto.ge(MIN_AY) & frame.lift.ge(MIN_LIFT-EPS))


def marcar(frame):
    d = frame.copy()
    d['criterios_principais'] = qualifica(d)
    lookup = {(frozenset(json.loads(r.antecedentes)), r.desfecho): r.confianca
              for r in d.itertuples()}
    redundant = []
    for r in d.itertuples():
        items = json.loads(r.antecedentes)
        redundant.append(any(lookup.get((frozenset(sub), r.desfecho), -np.inf) >= r.confianca-EPS
            for length in range(1, len(items)) for sub in itertools.combinations(items, length)))
    d['redundante'] = redundant
    d['selecionada_figura'] = False
    for target in TARGETS:
        idx = d.loc[d.criterios_principais & ~d.redundante & d.desfecho.eq(target)].sort_values(
            ['lift', 'n_conjunto', 'regra_id'], ascending=[False, False, True]).head(6).index
        d.loc[idx, 'selecionada_figura'] = True
    return d


def minerar(d, block, name):
    x = transacoes(d, BLOCKS[block])
    inventories, times = {}, []
    for method, fn in [('Apriori', apriori), ('FP-Growth', fpgrowth)]:
        start = perf_counter()
        options = {'low_memory': True} if method == 'Apriori' else {}
        sets = fn(x, min_support=MIN_SUPPORT, use_colnames=True, max_len=MAX_LEN, **options)
        inventories[method] = {tuple(sorted(r.itemsets)): float(r.support) for r in sets.itertuples()}
        times.append(dict(bloco=block, recorte=name, metodo=method, N=len(d),
                          itemsets=len(sets), segundos=perf_counter()-start))
    a, f = inventories['Apriori'], inventories['FP-Growth']
    assert a.keys() == f.keys(), 'Itemsets divergentes entre algoritmos'
    assert all(abs(a[k]-f[k]) < EPS for k in a), 'Suportes divergentes'
    save(pd.DataFrame([{'itens': json.dumps(list(k), ensure_ascii=False), 'suporte': v}
                       for k, v in sorted(a.items())]), f'itemsets_{name}_{block}')
    rules = association_rules(sets, num_itemsets=len(d), metric='confidence', min_threshold=0,
                              return_metrics=['support', 'confidence', 'lift'])
    rows = []
    for r in rules.itertuples():
        if len(r.consequents) != 1 or not 1 <= len(r.antecedents) <= 3:
            continue
        consequent = next(iter(r.consequents))
        if consequent not in ['desfecho='+t for t in TARGETS]:
            continue
        if any(i.startswith('desfecho=') for i in r.antecedents):
            continue
        result = metricas(d, x, r.antecedents, consequent.split('=', 1)[1])
        assert np.allclose([result['suporte'], result['confianca'], result['lift']],
                           [r.support, r.confidence, r.lift], atol=EPS)
        rows.append(result)
    result = pd.DataFrame(rows, columns=RULE_COLUMNS).sort_values('regra_id').reset_index(drop=True)
    assert result.regra_id.is_unique
    result = marcar(result).assign(bloco=block, recorte=name)
    save(result, f'candidatas_{name}_{block}')
    return result, pd.DataFrame(times)


def verificar(d, block, frozen):
    x = transacoes(d, BLOCKS[block])
    rows = []
    for r in frozen.itertuples():
        row = metricas(d, x, json.loads(r.antecedentes), r.desfecho)
        row.update(lift_descoberta=r.lift, confianca_descoberta=r.confianca,
                   suporte_descoberta=r.suporte, redundante_descoberta=r.redundante)
        rows.append(row)
    columns = RULE_COLUMNS + ['lift_descoberta', 'confianca_descoberta', 'suporte_descoberta',
                               'redundante_descoberta']
    result = pd.DataFrame(rows, columns=columns)
    result['mantem_criterios'] = qualifica(result)
    result['situacao_verificacao'] = np.select([
        result.n_antecedente.lt(MIN_A) | result.n_conjunto.lt(MIN_AY) | result.suporte.lt(MAIN_SUPPORT-EPS),
        result.lift.ge(MIN_LIFT-EPS), result.lift.ge(1)],
        ['contagens_ou_suporte_insuficientes', 'mantem_lift_1_20', 'lift_entre_1_e_1_20'],
        default='lift_abaixo_1')
    result['bloco'] = block
    save(result, f'verificacao_{block}')
    return result


def executar(d):
    parts = recortes(d)
    main, discovery, verified, timing, sensitivity = [], [], [], [], []
    # A busca termina antes de avaliar qualquer regra nas coortes de verificacao.
    for name in ['principal', 'descoberta']:
        for block in BLOCKS:
            rules, times = minerar(parts[name], block, name)
            (main if name == 'principal' else discovery).append(rules)
            timing.append(times)
            for threshold in [.01, .02, .05]:
                for target in TARGETS:
                    subset = rules.loc[qualifica(rules, threshold) & rules.desfecho.eq(target)]
                    sensitivity.append(dict(recorte=name, bloco=block, desfecho=target,
                        suporte_minimo=threshold, regras=len(subset), nao_redundantes=int((~subset.redundante).sum())))
    main, discovery = pd.concat(main, ignore_index=True), pd.concat(discovery, ignore_index=True)
    frozen = discovery.loc[discovery.criterios_principais].copy()
    save(frozen, 'regras_congeladas_descoberta')
    frozen_sha = sha(OUT / 'tabelas/regras_congeladas_descoberta.csv')
    for block in BLOCKS:
        verified.append(verificar(parts['verificacao'], block, frozen.loc[frozen.bloco.eq(block)]))
    assert frozen_sha == sha(OUT / 'tabelas/regras_congeladas_descoberta.csv')
    verified = pd.concat(verified, ignore_index=True)
    save(main, '04_candidatas_principal')
    save(main.loc[main.selecionada_figura], '05_destaques_principal')
    save(main.loc[main.n_itens.eq(1)], '06_regras_simples')
    save(pd.concat(timing, ignore_index=True), '07_concordancia_e_tempos')
    save(pd.DataFrame(sensitivity), '08_sensibilidade_suporte')
    save(verified, '09_verificacao_todas')
    summaries = []
    for (block, target), group in verified.groupby(['bloco', 'desfecho']):
        for which in ['todas', 'nao_redundantes']:
            g = group if which == 'todas' else group.loc[~group.redundante_descoberta]
            summaries.append(dict(bloco=block, desfecho=target, conjunto=which, descobertas=len(g),
                mantidas=int(g.mantem_criterios.sum()),
                percentual_mantido=100*g.mantem_criterios.mean() if len(g) else np.nan))
    save(pd.DataFrame(summaries), '10_resumo_verificacao')
    return main, discovery, verified


LABELS = {'sexo': 'Sexo', 'raca': 'Raca/cor', 'cotista': 'Cotista', 'idade': 'Idade',
          'forma_ingresso': 'Ingresso', 'media': 'Media', 'reprovacoes': 'Reprovacoes',
          'reprovacao_falta': 'Reprovacao por falta'}


def label(items, multiline=False):
    return ('\n' if multiline else '; ').join(
        LABELS.get(key, key) + ': ' + value
        for key, value in (i.split('=', 1) for i in json.loads(items)))


def tabela_legivel(d):
    out = d.copy()
    out['condicoes'] = out.antecedentes.map(label)
    return out[['bloco', 'desfecho', 'condicoes', 'n_antecedente', 'n_conjunto', 'confianca',
                'prevalencia', 'lift', 'diferenca_pp', 'razao_observado_esperado']]


def figuras(main, verified):
    (OUT / 'graficos').mkdir(parents=True, exist_ok=True)
    for block in BLOCKS:
        fig, axes = plt.subplots(1, 2, figsize=(15, 8), layout='constrained')
        for ax, target in zip(axes, TARGETS):
            g = main.loc[main.bloco.eq(block) & main.desfecho.eq(target) & main.selecionada_figura]
            g = g.sort_values(['lift', 'n_conjunto', 'regra_id'], ascending=[False, False, True])
            if g.empty:
                ax.text(.5, .5, 'Nenhuma regra atende aos criterios', ha='center', transform=ax.transAxes)
                continue
            pos = np.arange(len(g))
            ax.errorbar(g.confianca, pos, xerr=[g.confianca-g.ic_inferior, g.ic_superior-g.confianca],
                        fmt='o', capsize=3, color='#a23a32' if target == 'evasao' else '#207668')
            ax.axvline(g.prevalencia.iloc[0], linestyle='--', color='#666666', label='Frequencia geral')
            ax.set_yticks(pos, [label(x, True) for x in g.antecedentes], fontsize=8)
            for y, r in zip(pos, g.itertuples()):
                ax.annotate(f'{r.n_conjunto}/{r.n_antecedente}; lift {r.lift:.2f}',
                            (r.confianca, y), xytext=(0, 12), textcoords='offset points',
                            ha='center', fontsize=8)
            ax.set(xlim=(0, 1.08), ylim=(len(g)-.4, -.6), xlabel='Proporcao observada no grupo',
                   title=target.capitalize())
            ax.xaxis.set_major_formatter(PercentFormatter(1))
            ax.legend(loc='lower left', fontsize=8)
            ax.spines[['top', 'right']].set_visible(False)
        fig.suptitle(f'UFRN 2014-2019 | {block.replace("_", " + ")} | N=6340\n'
                     'Ate seis regras nao redundantes por desfecho; IC de Wilson descritivo', fontsize=12)
        fig.savefig(OUT / 'graficos' / f'regras_{block}.png', dpi=170)
        plt.show()
        plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout='constrained')
    for ax, block in zip(axes, BLOCKS):
        for target, color in [('evasao', '#a23a32'), ('conclusao', '#207668')]:
            g = verified.loc[verified.bloco.eq(block) & verified.desfecho.eq(target)]
            ax.scatter(g.lift_descoberta, g.lift, s=14, alpha=.35, label=target, color=color)
        ax.axhline(MIN_LIFT, linestyle='--', color='#666666')
        ax.set(xlabel='Lift na descoberta (2014-2017)', ylabel='Lift na verificacao (2018-2019)', title=block)
        ax.legend()
    fig.savefig(OUT / 'graficos/verificacao_lift.png', dpi=170)
    plt.show()
    plt.close(fig)


def conclusoes(main, verified, samples, retention):
    whole = samples.loc[samples.recorte.eq('principal')].set_index('desfecho')
    lines = ['# Resultados: regras de associacao UFRN', '',
        'Apriori e FP-Growth retornaram os mesmos itemsets e suportes nos dois blocos e recortes de busca.',
        '', f'- Amostra comum: {int(whole.N.iloc[0])} vinculos, coortes 2014-2019; '
        + '; '.join(f'{int(whole.loc[t, "n"])} {t} ({100*whole.loc[t, "prevalencia"]:.1f}%)' for t in TARGETS) + '.',
        '- Escola excluida por baixa cobertura. Renda excluida por cobertura e definicao inadequadas para esta comparacao.',
        '- Perfil: sexo, raca/cor, cotista, faixa etaria e forma de ingresso. Academico: media das notas, '
        'proporcao de reprovacoes e reprovacao por falta no semestre de ingresso.', '']
    loss = retention.groupby('desfecho')[['n_base', 'incluidos']].sum()
    lines.append('Retencao apos exigir perfil completo: ' + '; '.join(
        f'{t} {int(loss.loc[t,"incluidos"])}/{int(loss.loc[t,"n_base"])} '
        f'({100*loss.loc[t,"incluidos"]/loss.loc[t,"n_base"]:.1f}%)' for t in TARGETS) + '.')
    for block in BLOCKS:
        lines += ['', f'## {block.replace("_", " + ")}']
        for target in TARGETS:
            g = main.loc[main.bloco.eq(block) & main.desfecho.eq(target) & main.criterios_principais & ~main.redundante]
            lines.append(f'- {target}: {len(g)} regras nao redundantes atendem aos criterios principais.')
            for r in g.sort_values(['lift', 'n_conjunto', 'regra_id'], ascending=[False, False, True]).head(2).itertuples():
                lines.append(f'  - {label(r.antecedentes)}: {r.n_conjunto}/{r.n_antecedente} '
                    f'({100*r.confianca:.1f}%); referencia {100*r.prevalencia:.1f}%; lift {r.lift:.2f}.')
        g = verified.loc[verified.bloco.eq(block)]
        lines.append(f'- Verificacao em 2018-2019: {int(g.mantem_criterios.sum())}/{len(g)} regras '
                     f'descobertas em 2014-2017 mantiveram todos os criterios ({100*g.mantem_criterios.mean():.1f}%). '
                     'Denominador inclui regras redundantes; tabela separa os dois conjuntos.')
    lines += ['', '## Interpretacao',
        'As regras descrevem concentracoes de desfechos entre vinculos com saida terminal e desempenho elegivel, '
        'nao o risco de todos os ingressantes. A elevada frequencia de cancelamento exige comparar confianca '
        'com a referencia e com o lift. Sexo, raca/cor e cota nao tem efeitos independentes estimados por estas regras.',
        '', 'Grupos se sobrepoem. A busca seleciona padroes; IC de Wilson sao pontuais, nao testes de significancia '
        'corrigidos por essa selecao. As coortes de verificacao ja foram analisadas no TCC. Diferencas de '
        'acompanhamento e de composicao dos desfechos podem afetar a estabilidade.',
        '', 'Sem datas de cancelamento para a maioria dos casos, nao e possivel garantir que notas e reprovacoes '
        'antecederam a saida. Baixo desempenho pode inclusive refletir o processo de desligamento. '
        'Nao afirmar causalidade nem desempenho preditivo prospectivo.',
        '', 'Nenhum classificador ou validacao cruzada foi executado nesta etapa. O texto do TCC nao foi alterado.']
    text = '\n'.join(lines) + '\n'
    (OUT / 'resultados_resumidos.md').write_text(text, encoding='utf-8')
    return text


def finalizar(main, discovery, verified):
    assert sha(SOURCE) == SOURCE_SHA
    for d in [main, discovery, verified]:
        assert not d.duplicated(['bloco', 'regra_id']).any()
        assert d.n_conjunto.le(d.n_antecedente).all() and d.n_antecedente.le(d.N).all()
        assert d.suporte.between(0, 1).all()
        assert not d.antecedentes.str.contains('escola=|desfecho=|id_discente=|ano_ingresso=', regex=True).any()
    metadata = {'versao': 'ufrn_regras_20261031', 'fonte': str(SOURCE.relative_to(ROOT)),
        'fonte_sha256': sha(SOURCE), 'protocolo_sha256': sha(PROTOCOL),
        'codigo_sha256': sha(Path(__file__)), 'python': platform.python_version(),
        'pandas': pd.__version__, 'numpy': np.__version__, 'mlxtend': mlxtend.__version__,
        'blocos': BLOCKS, 'suporte_busca': MIN_SUPPORT, 'suporte_principal': MAIN_SUPPORT,
        'min_antecedente': MIN_A, 'min_conjunto': MIN_AY, 'min_lift': MIN_LIFT, 'max_len': MAX_LEN,
        'escola_excluida': True, 'cv_executada': False,
        'artefatos': {str(p.relative_to(OUT)): sha(p) for p in sorted(OUT.rglob('*'))
                     if p.is_file() and p.name != 'manifesto.json'}}
    (OUT / 'manifesto.json').write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding='utf-8')
    return {'candidatas_principal': len(main), 'candidatas_descoberta': len(discovery),
            'regras_verificadas': len(verified), 'verificacoes': 'OK', 'fonte_inalterada': True}
