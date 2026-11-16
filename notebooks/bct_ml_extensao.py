"""Bounded temporal extension; checkpoints never depend on test metrics."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / '.deps_ml_extensao'))
import json
import time
import warnings
from collections import Counter
import joblib
import numpy as np
import pandas as pd
import optuna
import xgboost
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedKFold, ParameterGrid
from sklearn.svm import SVC
from sklearn.metrics import brier_score_loss
from threadpoolctl import threadpool_limits
import bct_ml_avaliacao as old

TAG = 'ml_extensao_20261113'
SEED = 20261113
N_TRIALS = 24
MODELS = ['mlp_optuna', 'xgboost', 'svm_rbf']
ORDER = old.MODELS + MODELS
ARCH = ['16', '32', '64', '128', '32-16', '64-32', '64-32-16']
GRIDS = {
    'xgboost': list(ParameterGrid(dict(max_depth=[2, 4, 6], learning_rate=[.03, .1], balance=[False, True]))),
    'svm_rbf': list(ParameterGrid(dict(C=[.1, 1., 10.], gamma=['scale', .01], class_weight=[None, 'balanced'])))
}


def paths(ies):
    out = ROOT / 'outputs' / TAG / ies
    private = ROOT / 'dados_processados' / TAG / ies
    out.mkdir(parents=True, exist_ok=True)
    private.mkdir(parents=True, exist_ok=True)
    return out, private


def previous(ies):
    folder = ROOT / 'outputs/ml_avaliacao_20261030' / ies
    table = pd.read_csv(folder / 'metricas_temporais.csv')
    table = table.query("versao == 'bruta' and regra == 'f1_macro_validacao'").copy()
    table['origem'] = 'anterior'
    return table


def setup(ies):
    b, blocks, meta = old.load(ies)
    out, private = paths(ies)
    protocol = ROOT / 'docs/PROTOCOLO_extensao_ml_20261113.md'
    config = dict(ies=ies, fonte=meta, codigo=old.sha(__file__), codigo_anterior=old.sha(old.__file__),
                  protocolo=old.sha(protocol), seed=SEED, seed_estimador=old.SEED, trials=N_TRIALS,
                  architectures=ARCH, grids=GRIDS, versoes=dict(python=sys.version,
                  sklearn=sklearn.__version__, numpy=np.__version__, pandas=pd.__version__,
                  optuna=optuna.__version__, xgboost=xgboost.__version__, joblib=joblib.__version__),
                  comparacao_anterior_sha=old.sha(ROOT / 'outputs/ml_avaliacao_20261030' / ies / 'metricas_temporais.csv'))
    config = json.loads(json.dumps(config, default=str))
    path = out / 'configuracao_pre_ajuste.json'
    if path.exists():
        assert json.loads(path.read_text()) == config, 'Configuracao alterada: usar nova versao.'
    else:
        old.dump(path, config)
    parts = b.groupby(['particao', 'ano_ingresso']).alvo.agg(n='size', evasoes='sum').reset_index()
    parts['classe_0'] = parts.n - parts.evasoes
    parts['percentual'] = parts.n / len(b) * 100
    old.save(parts, out / 'particoes.csv')
    return b, blocks, out, private


def splits(train, ies):
    years = [2016, 2017, 2018] if ies == 'UNIFESP' else [2015, 2016, 2017]
    result = []
    for year in years:
        tr = np.flatnonzero(train.ano_ingresso.lt(year))
        va = np.flatnonzero(train.ano_ingresso.eq(year))
        assert not set(tr).intersection(va)
        assert train.iloc[tr].ano_ingresso.max() < train.iloc[va].ano_ingresso.min()
        assert train.iloc[tr].alvo.nunique() == train.iloc[va].alvo.nunique() == 2
        result.append((tr, va))
    return result


def build(ies, block, model, params, y):
    if model == 'mlp_optuna':
        p = dict(params)
        p['hidden_layer_sizes'] = tuple(map(int, p.pop('architecture').split('-')))
        return old.build(ies, block, 'mlp', p, old.SEED)
    pipe = old.build(ies, block, 'mlp', {}, old.SEED)
    if model == 'xgboost':
        p = dict(params)
        balanced = p.pop('balance')
        weight = float((np.asarray(y) == 0).sum() / (np.asarray(y) == 1).sum()) if balanced else 1.
        est = xgboost.XGBClassifier(**p, scale_pos_weight=weight, n_estimators=300,
            subsample=.8, colsample_bytree=.8, reg_lambda=1, objective='binary:logistic',
            eval_metric='logloss', tree_method='hist', n_jobs=1, random_state=old.SEED)
        pipe.set_params(modelo=est)
        return pipe
    pipe.set_params(modelo=SVC(**params, kernel='rbf', cache_size=256, random_state=old.SEED))
    return CalibratedClassifierCV(pipe, method='sigmoid',
        cv=StratifiedKFold(3, shuffle=True, random_state=old.SEED), ensemble=False, n_jobs=1)


def fit(data, ies, block, model, params):
    est = build(ies, block, model, params, data.alvo)
    cols = sum((list(x) for x in old.fields(ies, block, 'mlp')), [])
    start = time.monotonic()
    with warnings.catch_warnings(record=True) as caught, threadpool_limits(limits=1):
        warnings.simplefilter('always')
        est.fit(data[cols], data.alvo)
    log = [dict(categoria=k, mensagem=m, quantidade=n)
           for (k, m), n in Counter((w.category.__name__, str(w.message)) for w in caught).items()]
    return est, time.monotonic() - start, log


def candidate(train, ies, block, model, params, index, private):
    file = private / f'busca_{block}_{model}_{index}.joblib'
    if file.exists():
        saved = joblib.load(file)
        assert saved['params'] == params
        return saved
    rows, logs = [], []
    for fold, (tr, va) in enumerate(splits(train, ies)):
        est, secs, log = fit(train.iloc[tr], ies, block, model, params)
        p = old.probability(est, train.iloc[va])
        iteration = getattr(est['modelo'], 'n_iter_', None) if model == 'mlp_optuna' else None
        rows.append(dict(bloco=block, modelo=model, candidato=index, fold=fold,
                         ano_validacao=int(train.iloc[va].ano_ingresso.iloc[0]),
                         n_treino=len(tr), n_validacao=len(va), brier=float(brier_score_loss(train.iloc[va].alvo, p)),
                         segundos=secs, iteracoes=iteration, parametros=json.dumps(params)))
        logs.extend(dict(bloco=block, modelo=model, candidato=index, fold=fold, **w) for w in log)
    saved = dict(params=params, score=float(np.mean([r['brier'] for r in rows])), rows=rows, logs=logs)
    joblib.dump(saved, file)
    print(f'{ies} | {block} | {model} {index + 1}: Brier interno {saved["score"]:.4f}', flush=True)
    return saved


def select(train, ies, block, model, private, out):
    if model != 'mlp_optuna':
        values = [candidate(train, ies, block, model, p, i, private) for i, p in enumerate(GRIDS[model])]
        return min(enumerate(values), key=lambda q: (q[1]['score'], q[0]))[1]
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    file = private / f'estudo_{block}.joblib'
    if file.exists():
        study = joblib.load(file)
    else:
        study = optuna.create_study(direction='minimize', sampler=optuna.samplers.TPESampler(seed=SEED),
                                    pruner=optuna.pruners.NopPruner())
        prev = json.loads((ROOT / 'outputs/ml_avaliacao_20261030' / ies / 'escolhas_antes_teste.json').read_text())
        p = next(x['parametros'] for x in prev if x['modelo'] == 'mlp' and x['bloco'] == block).copy()
        p['architecture'] = '-'.join(map(str, p.pop('hidden_layer_sizes')))
        study.enqueue_trial(p)
    def objective(trial):
        p = dict(architecture=trial.suggest_categorical('architecture', ARCH),
                 alpha=trial.suggest_float('alpha', 1e-4, 10., log=True),
                 learning_rate_init=trial.suggest_float('learning_rate_init', 1e-4, 1e-2, log=True))
        return candidate(train, ies, block, model, p, trial.number, private)['score']
    completed = sum(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials)
    if completed < N_TRIALS:
        study.optimize(objective, n_trials=N_TRIALS - completed,
                       callbacks=[lambda s, t: joblib.dump(s, file)])
    old.save(study.trials_dataframe(), out / f'optuna_{block}.csv')
    return candidate(train, ies, block, model, study.best_params, study.best_trial.number, private)


def run(ies):
    b, blocks, out, private = setup(ies)
    train, val, test = [b[b.particao.eq(p)].reset_index(drop=True) for p in ['treino', 'validacao', 'teste']]
    choices, fitted = [], {}
    for block in blocks:
        for model in MODELS:
            checkpoint = private / f'final_{block}_{model}.joblib'
            if checkpoint.exists():
                item = joblib.load(checkpoint)
            else:
                best = select(train, ies, block, model, private, out)
                est, secs, log = fit(train, ies, block, model, best['params'])
                pv = old.probability(est, val)
                threshold = old.threshold(val.alvo, pv)
                vm = old.metrics(val.alvo, pv, threshold)
                choice = dict(bloco=block, modelo=model, parametros=best['params'],
                    brier_interno=best['score'], limiar=threshold, f1_macro_validacao=vm['f1_macro'],
                    brier_validacao=vm['brier'], segundos=secs,
                    variaveis=sum((list(x) for x in old.fields(ies, block, 'mlp')), []))
                item = dict(est=est, choice=choice, avisos=log)
                joblib.dump(item, checkpoint)
            choices.append(item['choice'])
            fitted[block, model] = item
    prior = previous(ies)
    # Freeze family selection, including previous models, before any new test prediction.
    selection_rows = [dict(bloco=c['bloco'], modelo=c['modelo'], f1_macro=c['f1_macro_validacao'],
                           brier=c['brier_validacao']) for c in choices]
    selection_rows.extend(prior.query("particao == 'validacao'")[['bloco','modelo','f1_macro','brier']].to_dict('records'))
    selection = pd.DataFrame(selection_rows)
    selection['ordem'] = selection.modelo.map({m: i for i, m in enumerate(ORDER)})
    winners = selection.sort_values(['bloco', 'f1_macro', 'brier', 'ordem'], ascending=[True, False, True, True]).groupby('bloco').head(1)
    frozen = dict(configuracoes=choices, selecionados_validacao=winners.to_dict('records'))
    freeze_path = out / 'escolhas_antes_teste.json'
    if freeze_path.exists():
        assert json.loads(freeze_path.read_text()) == json.loads(json.dumps(frozen, default=str))
    else:
        old.dump(freeze_path, frozen)
    rows, predictions = [], []
    for (block, model), item in fitted.items():
        for part, data in [('treino', train), ('validacao', val), ('teste', test)]:
            p = old.probability(item['est'], data)
            for rule, t in [('f1_macro_validacao', item['choice']['limiar']), ('fixo_0_5', .5)]:
                rows.append(dict(bloco=block, modelo=model, particao=part, regra=rule,
                    versao='sigmoide_interna' if model == 'svm_rbf' else 'bruta', origem='extensao', **old.metrics(data.alvo, p, t)))
            if part == 'teste':
                predictions.extend(dict(bloco=block, modelo=model, linha=i, alvo=int(y), probabilidade=float(q))
                    for i, (y, q) in enumerate(zip(data.alvo, p)))
    results = pd.DataFrame(rows)
    old.save(results, out / 'metricas_novas.csv')
    comparison = pd.concat([prior, results.query("regra == 'f1_macro_validacao'")], ignore_index=True)
    old.save(comparison, out / 'comparacao.csv')
    old.save(predictions, private / 'predicoes_teste_restritas.csv')
    searches, logs = [], []
    for path in sorted(private.glob('busca_*.joblib')):
        saved = joblib.load(path)
        searches.extend(saved['rows'])
        logs.extend(saved['logs'])
    for (block, model), item in fitted.items():
        logs.extend(dict(bloco=block, modelo=model, candidato='final', **w) for w in item['avisos'])
    old.save(searches, out / 'busca_temporal.csv')
    old.save(pd.DataFrame(logs, columns=['bloco','modelo','candidato','fold','categoria','mensagem','quantidade']), out / 'avisos.csv')
    old.dump(out / 'concluido.json', dict(escolhas_sha256=old.sha(freeze_path), modelos=len(fitted)))
    return comparison, pd.DataFrame(choices), winners


def summary(ies, comparison, choices, winners):
    text = [f'# {ies}: resultados da extensao temporal', '']
    for block in comparison.bloco.unique():
        test = comparison.query("particao == 'teste' and bloco == @block")
        winner = winners.loc[winners.bloco.eq(block), 'modelo'].iloc[0]
        text.extend([f'## {block}', f'Selecionado pela validacao: **{winner}**. Teste: n={int(test.n.iloc[0])}; '
                     f'prevalencia de evasao={test.prevalencia.iloc[0]:.1%}.', '',
                     '| Modelo | F1-macro | AP | ROC-AUC | Brier | TP | FP | FN | TN |',
                     '|---|---:|---:|---:|---:|---:|---:|---:|---:|'])
        for r in test.itertuples():
            text.append(f'| {r.modelo} | {r.f1_macro:.3f} | {r.ap:.3f} | {r.roc_auc:.3f} | {r.brier:.3f} | '
                        f'{r.tp} | {r.fp} | {r.fn} | {r.tn} |')
        text.append('')
    text.extend(['## Configuracoes escolhidas', *[f'- {r.bloco}, {r.modelo}: {r.parametros}; limiar={r.limiar:.2f}.'
                 for r in choices.itertuples()], '',
                 'Parametros: menor Brier interno; limiar e familia: F1-macro na validacao final. '
                 'Nao selecionar pelo maior valor da tabela de teste. Teste ja examinado no TCC; extensao exploratoria. '
                 'SVM inclui calibracao sigmoide interna. A CV longa nao foi repetida.'])
    return '\n'.join(text)


def plot(comparison, out):
    import matplotlib.pyplot as plt
    blocks = list(comparison.bloco.unique())
    fig, axes = plt.subplots(len(blocks), 2, figsize=(11, 3.5 * len(blocks)), squeeze=False, layout='constrained')
    for i, block in enumerate(blocks):
        data = comparison.query("bloco == @block and particao == 'teste'").set_index('modelo').reindex(ORDER)
        for j, metric in enumerate(['f1_macro', 'roc_auc']):
            axes[i,j].barh(data.index, data[metric], color=['#757575']*4 + ['#167c80','#b34b47','#466ea0'])
            axes[i,j].set(xlim=(0,1), title=f'{block}: {metric}', xlabel='Teste temporal')
            axes[i,j].invert_yaxis()
    fig.savefig(out / 'comparacao_teste.png', dpi=160)
    plt.show()
    plt.close(fig)
