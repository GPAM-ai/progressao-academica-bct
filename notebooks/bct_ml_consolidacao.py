"""Inspecao dos modelos congelados e consolidacao; nao contem chamadas de treino."""
from pathlib import Path
import json

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, brier_score_loss
from threadpoolctl import threadpool_limits

import bct_ml_avaliacao as ml

ROOT = ml.ROOT
OUT = ROOT / 'outputs/consolidacao_ml_20261101'
REPEATS, SEED = 30, 20261101
LABELS = {'sexo': 'Sexo', 'raca': 'Raca/cor', 'cotista': 'Cota',
    'forma_ingresso': 'Forma de ingresso', 'escola': 'Escola de origem',
    'idade_ingresso': 'Idade de ingresso', 'log_renda': 'Renda (log)',
    'disciplinas_avaliadas': 'Disciplinas avaliadas', 'numero_reprovacoes': 'Numero de reprovacoes',
    'proporcao_reprovacoes': 'Proporcao de reprovacoes', 'media_notas': 'Media das notas',
    'media_faltas': 'Media de faltas', 'proporcao_reprovacoes_faltas': 'Reprovacoes por falta (prop.)',
    'bloco_academico': 'Academico (conjunto)', 'bloco_perfil': 'Perfil (conjunto)'}


def read_results(ies):
    folder = ROOT / 'outputs/ml_avaliacao_20261030' / ies
    metrics = pd.read_csv(folder / 'metricas_temporais.csv')
    choices = pd.DataFrame(json.loads((folder / 'escolhas_antes_teste.json').read_text(encoding='utf-8')))
    cv = pd.read_csv(folder / 'cv_resumo.csv')
    folds = pd.read_csv(folder / 'cv_folds.csv')
    expected = 15*len(choices)*2
    assert len(folds) == expected and not folds.duplicated(['bloco','modelo','versao','repeticao','fold']).any()
    assert folds.groupby(['bloco','modelo','versao']).size().eq(15).all()
    for key, group in folds.groupby(['bloco','modelo','versao']):
        row = cv.set_index(['bloco','modelo','versao']).loc[key]
        for metric in ['f1_macro','f1_evasao','f1_classe_0','ap','roc_auc','brier']:
            assert np.isclose(row[metric+'_mean'], group[metric].mean())
            assert np.isclose(row[metric+'_std'], group[metric].std())
    return metrics, choices, cv


def refresh_summary(ies):
    metrics, choices, cv = read_results(ies)
    summary = ml.findings(metrics, choices, cv).replace(
        'Mais treino, limiar macro e versao principal mudaram juntos; nao isolar seu efeito.',
        'Na UFRN, treino maior, limiar macro e versao principal mudaram juntos; nao isolar seu efeito. '
        'Na UNIFESP, as particoes principais foram preservadas.')
    folder = ROOT / 'outputs/ml_avaliacao_20261030' / ies
    (folder / 'RESUMO.md').write_text('# '+ies+': avaliacao de modelos\n\n'+summary+'\n', encoding='utf-8')
    return summary


def diagnosticos():
    OUT.mkdir(parents=True, exist_ok=True)
    tables, cv_tables, warning_tables = [], [], []
    for ies in ['UNIFESP','UFRN']:
        metrics, _, cv = read_results(ies)
        main = metrics.query("versao == 'bruta' and regra == 'f1_macro_validacao'").copy()
        tables.append(main.assign(instituicao=ies))
        cv_tables.append(cv.query("versao == 'bruta'").assign(instituicao=ies))
        for kind in ['temporal','cv']:
            w = pd.read_csv(ROOT / f'outputs/ml_avaliacao_20261030/{ies}/avisos_{kind}.csv')
            w['ajuste_final'] = w.ajuste.str.endswith('/final')
            warning_tables.append(w.groupby(['modelo','categoria','ajuste_final']).quantidade.sum().reset_index()
                                  .assign(instituicao=ies, experimento=kind))
    temporal, cv, warnings = pd.concat(tables), pd.concat(cv_tables), pd.concat(warning_tables)
    for frame, name in [(temporal,'comparacao_temporal'), (cv,'comparacao_cv'), (warnings,'avisos_resumidos')]:
        ml.save(frame, OUT / f'{name}.csv')
    gap = temporal.pivot(index=['instituicao','bloco','modelo'], columns='particao', values=['roc_auc','f1_macro','brier'])
    gap.columns = ['_'.join(x) for x in gap.columns]
    gap['queda_auc_treino_validacao'] = gap.roc_auc_treino-gap.roc_auc_validacao
    gap['queda_auc_treino_teste'] = gap.roc_auc_treino-gap.roc_auc_teste
    gap = gap.reset_index()
    ml.save(gap, OUT/'diferencas_treino_validacao_teste.csv')
    return temporal, cv, warnings, gap


def scores(estimator, x, y, threshold):
    p = ml.probability(estimator, x)
    return {'roc_auc': roc_auc_score(y,p), 'ap': average_precision_score(y,p),
            'f1_macro': f1_score(y,p>=threshold,average='macro',labels=[0,1],zero_division=0),
            'neg_brier': -brier_score_loss(y,p)}


def shuffle_group(x, columns, positions):
    changed = x.copy(deep=True)
    for col in columns:
        changed[col] = x[col].iloc[positions].to_numpy()
    return changed


def importancia():
    OUT.mkdir(parents=True, exist_ok=True)
    b, _, _ = ml.load('UFRN')
    cats, nums = ml.fields('UFRN','perfil_academico','random_forest')
    test = b.loc[b.particao.eq('teste')].copy()
    x, y = test[cats+nums].reset_index(drop=True), test.alvo.reset_index(drop=True)
    original = x.copy(deep=True)
    source = ROOT / 'dados_processados/ml_avaliacao_20261030/UFRN'
    files = {model: source/f'perfil_academico_{model}.joblib' for model in ml.MODELS}
    hashes = {model: ml.sha(path) for model,path in files.items()}
    config = dict(modelos_sha256=hashes, fonte_sha256=ml.sha(ROOT/'dados_processados/ml_evasao_ufrn_17/base_ml_ufrn_restrita.csv.gz'),
        codigo_sha256=ml.sha(__file__), modelos_codigo_sha256=ml.sha(ml.__file__),
        n_teste=len(test), ano_teste=2019, n_repeticoes=REPEATS, semente=SEED,
        versao='bruta', limiar='f1_macro_validacao', variaveis=list(x.columns), n_jobs_predicao=1,
        grupos={'bloco_academico':ml.ACADEMIC,'bloco_perfil':cats+['idade_ingresso','log_renda']})
    frozen = OUT/'importancia_configuracao.json'
    if frozen.exists():
        previous = json.loads(frozen.read_text(encoding='utf-8'))
        if previous != config and not (OUT/'importancia_concluida.json').exists():
            differences = {k for k in set(previous)|set(config) if previous.get(k)!=config.get(k)}
            assert differences <= {'codigo_sha256','n_jobs_predicao'}, 'Mudanca analitica nao autorizada.'
            ml.dump(OUT/'importancia_tentativa_interrompida.json',previous)
            ml.dump(frozen,config)
        else:
            assert previous == config, 'Inspecao mudou: revisar registro.'
    else:
        ml.dump(frozen,config)
    cached = OUT/'importancia_resumo.csv'
    if cached.exists():
        assert (OUT/'importancia_concluida.json').exists()
        complete = json.loads((OUT/'importancia_concluida.json').read_text(encoding='utf-8'))
        assert complete['resumo_sha256'] == ml.sha(cached)
        assert complete['repeticoes_sha256'] == ml.sha(OUT/'importancia_repeticoes.csv')
        return pd.read_csv(cached)
    temporal, _, _ = read_results('UFRN')
    rows = []
    for model in ml.MODELS:
        checkpoint = OUT/f'importancia_{model}_checkpoint.csv'
        if checkpoint.exists():
            saved = pd.read_csv(checkpoint)
            assert len(saved)==(len(x.columns)+2)*4*REPEATS
            rows.extend(saved.to_dict('records'))
            print(f'{model}: checkpoint completo reutilizado.',flush=True)
            continue
        first = len(rows)
        est, _, thresholds = joblib.load(files[model])
        if model == 'random_forest':
            est.named_steps['modelo'].n_jobs = 1
        def scorer(estimator, data, target):
            return scores(estimator,data,target,thresholds['bruta'])
        baseline = scorer(est,x,y)
        expected = temporal.query("bloco == 'perfil_academico' and modelo == @model and particao == 'teste' and versao == 'bruta' and regra == 'f1_macro_validacao'").iloc[0]
        for metric, value in baseline.items():
            assert np.isclose(value, -expected.brier if metric=='neg_brier' else expected[metric], atol=1e-12)
        with threadpool_limits(limits=1):
            result = permutation_importance(est,x,y,scoring=scorer,n_repeats=REPEATS,random_state=SEED,n_jobs=1)
        for metric, values in result.items():
            for col, repetitions in zip(x.columns,values.importances):
                for repeat, drop in enumerate(repetitions,1):
                    rows.append(dict(modelo=model,tipo='variavel',variavel=col,metrica=metric,
                                     repeticao=repeat,queda=drop,referencia=baseline[metric]))
        for group, columns in config['grupos'].items():
            rng = np.random.default_rng(SEED)
            for repeat in range(1,REPEATS+1):
                changed = shuffle_group(x,columns,rng.permutation(len(x)))
                s = scorer(est,changed,y)
                for metric,value in s.items():
                    rows.append(dict(modelo=model,tipo='bloco',variavel=group,metrica=metric,
                                     repeticao=repeat,queda=baseline[metric]-value,referencia=baseline[metric]))
        print(f'{ml.LABELS[model]}: importancia calculada, sem novo ajuste.',flush=True)
        ml.save(pd.DataFrame(rows[first:]),checkpoint)
    pd.testing.assert_frame_equal(x,original)
    assert hashes == {model: ml.sha(path) for model,path in files.items()}
    repetitions = pd.DataFrame(rows)
    assert len(repetitions)==len(ml.MODELS)*(len(x.columns)+2)*4*REPEATS
    assert np.isfinite(repetitions[['queda','referencia']]).all().all()
    summary = repetitions.groupby(['modelo','tipo','variavel','metrica'],sort=False).agg(
        queda_media=('queda','mean'),dp_permutacoes=('queda',lambda s:s.std(ddof=0)),
        referencia=('referencia','first'),repeticoes=('queda','size')).reset_index()
    assert summary.repeticoes.eq(REPEATS).all()
    ml.save(repetitions,OUT/'importancia_repeticoes.csv')
    ml.save(summary,cached)
    ml.dump(OUT/'importancia_concluida.json',dict(resumo_sha256=ml.sha(cached),
        repeticoes_sha256=ml.sha(OUT/'importancia_repeticoes.csv'),modelos_preservados=True,novos_ajustes=0))
    return summary


def figura_importancia(summary):
    d = summary.query("tipo == 'variavel' and metrica == 'roc_auc'")
    order = d.query("modelo == 'random_forest'").sort_values('queda_media').variavel.tolist()
    fig, axes = plt.subplots(1,4,figsize=(14,5),sharex=True,sharey=True,layout='constrained')
    for ax, model in zip(axes,ml.MODELS):
        g = d.loc[d.modelo.eq(model)].set_index('variavel').loc[order]
        ax.errorbar(g.queda_media,np.arange(len(g)),xerr=g.dp_permutacoes,fmt='o',capsize=3,color='#207668')
        ax.axvline(0,color='#777777',ls='--',lw=1)
        ax.set(title=ml.LABELS[model],xlabel='Queda da ROC-AUC')
        ax.spines[['top','right']].set_visible(False)
    axes[0].set_yticks(np.arange(len(order)),[LABELS[x] for x in order],fontsize=9)
    fig.suptitle('UFRN | teste 2019 | media e desvio-padrao de 30 permutacoes',fontsize=12)
    fig.savefig(OUT/'importancia_ufrn.png',dpi=180)
    fig.savefig(OUT/'importancia_ufrn.pdf')
    plt.show()
    plt.close(fig)


def resumo_importancia(summary):
    lines = ['**Importancia nos modelos atuais da UFRN:**']
    for model in ml.MODELS:
        s = summary.query("tipo == 'variavel' and metrica == 'roc_auc' and modelo == @model").sort_values('queda_media',ascending=False)
        lines.append(f'- {ml.LABELS[model]}: '+ '; '.join(f'{LABELS[r.variavel]} {r.queda_media:.3f}' for r in s.head(3).itertuples()) + ' (queda media de ROC-AUC).')
    lines += ['', 'Importancia mede dependencia do modelo, nao efeito causal ou direcao da associacao. '
        'Variaveis correlacionadas podem dividir importancia; a permutacao conjunta dos blocos ajuda a examinar essa dependencia. '
        'Desvios sao variacao entre permutacoes, nao IC. Os modelos e limiares ficaram fixos; nenhuma variavel foi selecionada por este ranking.',
        '', 'Escola e renda permanecem nos modelos originais, com a imputacao aprendida no treino; '
        'a exclusao de escola solicitada para regras de associacao nao foi aplicada retroativamente ao ML. '
        'A cobertura reduzida limita a interpretacao dessas duas variaveis. Sem datas de cancelamento completas, '
        'a inspecao continua retrospectiva.']
    text = '\n'.join(lines)
    (OUT/'resumo_importancia.md').write_text(text+'\n',encoding='utf-8')
    return text
