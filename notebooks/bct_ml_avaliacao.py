"""Avaliacao temporal e cruzada dos quatro classificadores; protocolo 20261030."""
from pathlib import Path
from collections import Counter
import hashlib
import json
import time
import warnings
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
    brier_score_loss, confusion_matrix, f1_score, log_loss, precision_score, recall_score,
    roc_auc_score, roc_curve, precision_recall_curve)
from sklearn.model_selection import ParameterGrid, StratifiedKFold
from sklearn.naive_bayes import CategoricalNB
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (FunctionTransformer, KBinsDiscretizer, OneHotEncoder,
                                    OrdinalEncoder, StandardScaler)
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
SEED = 20261030
MODELS = ['logistica_l2', 'naive_bayes', 'random_forest', 'mlp']
LABELS = dict(logistica_l2='Regressao logistica', naive_bayes='Naive Bayes',
              random_forest='Random Forest', mlp='MLP')
UNIFESP_CAT = ['sexo', 'raca', 'escola', 'cota', 'turno', 'renda', 'trabalho', 'familiar',
              'graduacao_anterior', 'responsavel_financeiro', 'pessoas_renda',
              'deslocamento_previsto', 'tem_filhos']
UFRN_CAT = ['sexo', 'raca', 'cotista', 'forma_ingresso', 'escola']
ACADEMIC = ['disciplinas_avaliadas', 'numero_reprovacoes', 'proporcao_reprovacoes',
            'media_notas', 'media_faltas', 'proporcao_reprovacoes_faltas']
GRIDS = {
    'logistica_l2': list(ParameterGrid({'C': [.1, 1., 10.], 'class_weight': [None, 'balanced']})),
    'naive_bayes': list(ParameterGrid({'alpha': [.1, 1., 5.]})),
    'random_forest': list(ParameterGrid({'max_depth': [5, None], 'min_samples_leaf': [10, 30],
                                        'class_weight': [None, 'balanced']})),
    'mlp': list(ParameterGrid({'hidden_layer_sizes': [(32,), (64,), (32, 16)],
                               'alpha': [.01, 1.], 'learning_rate_init': [.001, .003]})),
}
FIXED = dict(random_forest=dict(n_estimators=300, n_jobs=2),
             logistica_l2=dict(max_iter=3000, solver='lbfgs'),
             mlp=dict(activation='relu', solver='adam', batch_size=128, max_iter=400,
                      early_stopping=False, tol=1e-4, n_iter_no_change=20),
             naive_bayes=dict(min_categories=6))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=True, indent=2, default=str) + '\n', encoding='utf-8')


def save(table, path):
    pd.DataFrame(table).to_csv(path, index=False, encoding='utf-8-sig')


def fields(ies, block, model):
    if ies == 'UNIFESP':
        return (UNIFESP_CAT + ['idade'], []) if model == 'naive_bayes' else (UNIFESP_CAT, ['idade_numerica'])
    return UFRN_CAT, ['idade_ingresso', 'log_renda'] + (ACADEMIC if block == 'perfil_academico' else [])


def load(ies):
    meta = json.loads((ROOT / 'outputs/protocolo_ml_20261030/manifesto_fontes.json').read_text(encoding='utf-8'))[ies]
    path = ROOT / meta['arquivo']
    assert sha(path) == meta['sha256'], 'Base mudou: revisar protocolo.'
    b = pd.read_csv(path)
    key = 'id_aluno' if ies == 'UNIFESP' else 'id_discente'
    assert b[key].notna().all() and b[key].is_unique and len(b) == meta['n']
    assert set(b.alvo.unique()) == {0, 1}
    b['alvo'] = b.alvo.astype(int)
    train_end, val_year = meta['treino_anos'][1], meta['validacao_ano']
    old_test = set(b.loc[b.particao.eq('teste'), key])
    b['particao'] = np.where(b.ano_ingresso.le(train_end), 'treino',
                            np.where(b.ano_ingresso.eq(val_year), 'validacao', 'teste'))
    assert old_test == set(b.loc[b.particao.eq('teste'), key])
    if ies == 'UFRN':
        assert b.ano_academico.eq(b.ano_ingresso).all()
        assert b.periodo_academico.eq(b.periodo_ingresso).all()
    blocks = ['perfil'] if ies == 'UNIFESP' else ['perfil', 'perfil_academico']
    for block in blocks:
        for model in MODELS:
            cats, nums = fields(ies, block, model)
            for c in cats:
                b[c] = b[c].astype(object).where(b[c].notna(), np.nan)
            if ies == 'UNIFESP':
                assert b[cats + nums].notna().all().all(), 'Ausencias UNIFESP inesperadas.'
    return b, blocks, meta


def setup(ies):
    b, blocks, meta = load(ies)
    out = ROOT / 'outputs/ml_avaliacao_20261030' / ies
    private = ROOT / 'dados_processados/ml_avaliacao_20261030' / ies
    out.mkdir(parents=True, exist_ok=True)
    private.mkdir(parents=True, exist_ok=True)
    config = dict(ies=ies, fonte=meta, grades=GRIDS, fixos=FIXED, semente=SEED,
                  modelos=MODELS, blocos=blocks, sklearn=sklearn.__version__, numpy=np.__version__,
                  pandas=pd.__version__, codigo_sha256=sha(__file__),
                  protocolo_sha256=sha(ROOT / 'docs/PROTOCOLO_avaliacao_ml_20261030.md'),
                  principal='bruta; limiar por F1-macro na validacao',
                  cv='5 externos x 3 repeticoes; 3 internos; somente desenvolvimento')
    frozen = out / 'configuracao_pre_ajuste.json'
    serial = json.loads(json.dumps(config, default=str))
    if frozen.exists():
        assert json.loads(frozen.read_text(encoding='utf-8')) == serial, 'Configuracao mudou; nao sobrescrever experimento.'
    else:
        dump(frozen, serial)
    partitions = b.groupby(['particao', 'ano_ingresso']).alvo.agg(n='size', evasoes='sum').reset_index()
    partitions['classe_0'] = partitions.n - partitions.evasoes
    partitions['percentual_amostra'] = 100 * partitions.n / len(b)
    save(partitions, out / 'particoes.csv')
    return b, blocks, out, private


def plus_one(x):
    return np.asarray(x) + 1


def build(ies, block, model, params, seed):
    cats, nums = fields(ies, block, model)
    if model == 'naive_bayes':
        cat = Pipeline([('imputar', SimpleImputer(strategy='constant', fill_value='NAO_INFORMADO', keep_empty_features=True)),
                        ('codificar', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)),
                        ('reservar_zero', FunctionTransformer(plus_one))])
        num = Pipeline([('imputar', SimpleImputer(strategy='median', keep_empty_features=True)),
                        ('faixas', KBinsDiscretizer(n_bins=5, encode='ordinal', strategy='quantile', subsample=None,
                                                   quantile_method='averaged_inverted_cdf')),
                        ('reservar_zero', FunctionTransformer(plus_one))])
        estimator = CategoricalNB(**FIXED[model], **params)
    else:
        cat = Pipeline([('imputar', SimpleImputer(strategy='constant', fill_value='NAO_INFORMADO', keep_empty_features=True)),
                        ('codificar', OneHotEncoder(handle_unknown='ignore', sparse_output=False))])
        num = Pipeline([('imputar', SimpleImputer(strategy='median', keep_empty_features=True)), ('escala', StandardScaler())])
        cls = {'logistica_l2': LogisticRegression, 'random_forest': RandomForestClassifier, 'mlp': MLPClassifier}[model]
        estimator = cls(**FIXED[model], **params, random_state=seed)
    prep = ColumnTransformer([('categoricas', cat, cats), ('numericas', num, nums)], sparse_threshold=0)
    return Pipeline([('preparo', prep), ('modelo', estimator)])


def fit_model(data, ies, block, model, params, seed, warnings_log, tag):
    est = build(ies, block, model, params, seed)
    cats, nums = fields(ies, block, model)
    start = time.monotonic()
    with warnings.catch_warnings(record=True) as caught, threadpool_limits(limits=1):
        warnings.simplefilter('always')
        est.fit(data[cats + nums], data.alvo)
    for (kind, message), count in Counter((w.category.__name__, str(w.message)) for w in caught).items():
        warnings_log.append(dict(ajuste=tag, modelo=model, categoria=kind, mensagem=message, quantidade=count))
    return est, time.monotonic() - start


def probability(est, data):
    with threadpool_limits(limits=1):
        p = est.predict_proba(data)[:, 1]
    assert np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()
    return p


def logit(p):
    p = np.clip(np.asarray(p), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)).reshape(-1, 1)


def calibrator(p, y):
    return LogisticRegression(C=1e6, max_iter=2000, random_state=SEED).fit(logit(p), y)


def calibrated(cal, p):
    return cal.predict_proba(logit(p))[:, 1]


def threshold(y, p):
    candidates = np.arange(1, 100) / 100
    scores = np.array([f1_score(y, p >= t, average='macro', labels=[0, 1], zero_division=0) for t in candidates])
    return float(candidates[np.flatnonzero(np.isclose(scores, scores.max(), rtol=0, atol=1e-12))[-1]])


def metrics(y, p, t):
    y, p = np.asarray(y), np.asarray(p)
    assert set(np.unique(y)) == {0, 1}
    pred = p >= t
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    f0, f1 = f1_score(y, pred, average=None, labels=[0, 1], zero_division=0)
    return dict(n=len(y), positivos=int(y.sum()), prevalencia=float(y.mean()), limiar=t,
        f1_macro=float((f0 + f1) / 2), f1_evasao=float(f1), f1_classe_0=float(f0),
        f1_weighted=float(f1_score(y, pred, average='weighted', zero_division=0)),
        precisao=float(precision_score(y, pred, zero_division=0)), recall=float(recall_score(y, pred)),
        acuracia=float(accuracy_score(y, pred)), acuracia_balanceada=float(balanced_accuracy_score(y, pred)),
        ap=float(average_precision_score(y, p)), roc_auc=float(roc_auc_score(y, p)),
        brier=float(brier_score_loss(y, p)), log_loss=float(log_loss(y, p, labels=[0, 1])),
        tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp), sem_alertas=not bool(pred.any()))


def select(data, splits, ies, block, model, seed, log, tag):
    trials, candidates = [], []
    for i, params in enumerate(GRIDS[model]):
        oof = np.full(len(data), np.nan)
        scores = []
        for fold, (tr, va) in enumerate(splits):
            assert not set(tr).intersection(va)
            assert data.iloc[tr].alvo.nunique() == data.iloc[va].alvo.nunique() == 2
            est, elapsed = fit_model(data.iloc[tr], ies, block, model, params, seed, log, f'{tag}/{i}/{fold}')
            p = probability(est, data.iloc[va])
            oof[va] = p
            score = float(brier_score_loss(data.iloc[va].alvo, p))
            scores.append(score)
            trials.append(dict(bloco=block, modelo=model, candidato=i, fold=fold, parametros=json.dumps(params),
                               brier=score, segundos=elapsed, iteracoes=getattr(est['modelo'], 'n_iter_', None)))
        candidates.append((float(np.mean(scores)), i, params, oof))
    best = min(candidates, key=lambda z: (z[0], z[1]))
    return best, trials


def temporal(ies, b, blocks, out, private):
    train = b[b.particao.eq('treino')].reset_index(drop=True)
    val = b[b.particao.eq('validacao')].reset_index(drop=True)
    test = b[b.particao.eq('teste')].reset_index(drop=True)
    years = [2016, 2017, 2018] if ies == 'UNIFESP' else [2015, 2016, 2017]
    splits = [(np.flatnonzero(train.ano_ingresso.lt(y)), np.flatnonzero(train.ano_ingresso.eq(y))) for y in years]
    fitted, choices, trials, log, losses = {}, [], [], [], []
    for block in blocks:
        for model in MODELS:
            print(f'{ies} | temporal | {block} | {model}: selecionando', flush=True)
            (score, index, params, oof), grid_results = select(train, splits, ies, block, model, SEED, log, f'temporal/{block}/{model}')
            trials.extend(grid_results)
            good = np.isfinite(oof)
            cal = calibrator(oof[good], train.alvo.to_numpy()[good])
            est, elapsed = fit_model(train, ies, block, model, params, SEED, log, f'temporal/{block}/{model}/final')
            pv = probability(est, val)
            limits = {v: threshold(val.alvo, q) for v, q in [('bruta', pv), ('calibrada', calibrated(cal, pv))]}
            vm = metrics(val.alvo, pv, limits['bruta'])
            choices.append(dict(bloco=block, modelo=model, parametros=params, brier_interno=score,
                                limiares=limits, f1_macro_validacao=vm['f1_macro'], brier_validacao=vm['brier'],
                                variaveis=sum((list(x) for x in fields(ies, block, model)), []),
                                iteracoes=getattr(est['modelo'], 'n_iter_', None), segundos_ajuste_final=elapsed))
            fitted[block, model] = (est, cal, limits)
            joblib.dump((est, cal, limits), private / f'{block}_{model}.joblib')
            losses.extend(dict(bloco=block, modelo=model, epoca=i + 1, perda=float(loss))
                          for i, loss in enumerate(getattr(est['modelo'], 'loss_curve_', [])))
            save(trials, out / 'busca_temporal.csv')
            save(log, out / 'avisos_temporal.csv')
            print(f'{ies} | {block} | {model}: selecao concluida', flush=True)
    dump(out / 'escolhas_antes_teste.json', choices)
    selections_hash = sha(out / 'escolhas_antes_teste.json')
    results, predictions = [], []
    for (block, model), (est, cal, limits) in fitted.items():
        for part, data in [('treino', train), ('validacao', val), ('teste', test)]:
            p = probability(est, data)
            for version, q in [('bruta', p), ('calibrada', calibrated(cal, p))]:
                for rule, limit in [('f1_macro_validacao', limits[version]), ('fixo_0_5', .5)]:
                    results.append(dict(bloco=block, modelo=model, particao=part, versao=version, regra=rule,
                                        **metrics(data.alvo, q, limit)))
                if part == 'teste':
                    predictions.extend(dict(linha=i, bloco=block, modelo=model, versao=version,
                                            alvo=int(y), probabilidade=float(pp))
                                       for i, (y, pp) in enumerate(zip(data.alvo, q)))
    refs = []
    for part, data in [('validacao', val), ('teste', test)]:
        for name, prob in [('constante_prevalencia_treino', float(train.alvo.mean())),
                            ('sempre_majoritaria', float(train.alvo.mean() >= .5)), ('sempre_evasao', 1.)]:
            refs.append(dict(particao=part, modelo=name, **metrics(data.alvo, np.full(len(data), prob), .5)))
    save(results, out / 'metricas_temporais.csv')
    save(refs, out / 'referencias_temporais.csv')
    save(losses, out / 'curvas_perda_mlp.csv')
    save(predictions, private / 'predicoes_temporais_restritas.csv')
    dump(out / 'conclusao_temporal.json', dict(escolhas_sha256=selections_hash, modelos=len(fitted),
                                              nota='Teste avaliado depois de salvar escolhas; dados ja explorados anteriormente.'))
    return pd.DataFrame(results), pd.DataFrame(refs), pd.DataFrame(choices), pd.DataFrame(predictions)


def cross_validation(ies, b, blocks, out, private):
    dev = b[b.particao.ne('teste')].reset_index(drop=True)
    rows, refs, choices, warnings_log, trial_rows = [], [], [], [], []
    for repeat, seed in enumerate([SEED, SEED + 1, SEED + 2]):
        outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        for fold, (tr, va) in enumerate(outer.split(dev, dev.alvo)):
            assert not set(tr).intersection(va)
            train, held = dev.iloc[tr].reset_index(drop=True), dev.iloc[va].reset_index(drop=True)
            inner = list(StratifiedKFold(n_splits=3, shuffle=True, random_state=seed).split(train, train.alvo))
            for block in blocks:
                for model in MODELS:
                    tag = f'cv/{repeat}/{fold}/{block}/{model}'
                    checkpoint = private / f'cv_{repeat}_{fold}_{block}_{model}.joblib'
                    if checkpoint.exists():
                        result = joblib.load(checkpoint)
                    else:
                        print(f'{ies} | CV {repeat + 1}/3 fold {fold + 1}/5 | {block} | {model}', flush=True)
                        local_log = []
                        (score, _, params, oof), trials = select(train, inner, ies, block, model, seed, local_log, tag)
                        assert np.isfinite(oof).all()
                        # Each calibration holdout is excluded from its calibrator fit.
                        cal_oof = np.full(len(train), np.nan)
                        for ct, cv in inner:
                            cal_oof[cv] = calibrated(calibrator(oof[ct], train.alvo.iloc[ct]), oof[cv])
                        limits = dict(bruta=threshold(train.alvo, oof), calibrada=threshold(train.alvo, cal_oof))
                        cal = calibrator(oof, train.alvo)
                        est, _ = fit_model(train, ies, block, model, params, seed, local_log, tag + '/final')
                        choice = dict(repeticao=repeat + 1, fold=fold + 1, bloco=block, modelo=model,
                                      parametros=params, limiares=limits, brier_interno=score)
                        # Freeze inner choices before predicting the outer holdout.
                        dump(private / f'cv_escolha_{repeat}_{fold}_{block}_{model}.json', choice)
                        p = probability(est, held)
                        item_rows = [dict(repeticao=repeat + 1, fold=fold + 1, bloco=block, modelo=model,
                                          versao=v, **metrics(held.alvo, q, limits[v]))
                                     for v, q in [('bruta', p), ('calibrada', calibrated(cal, p))]]
                        result = dict(rows=item_rows, choice=choice, warnings=local_log,
                                      trials=[dict(repeticao=repeat + 1, fold_externo=fold + 1, **t) for t in trials])
                        joblib.dump(result, checkpoint)
                    rows.extend(result['rows'])
                    choices.append(result['choice'])
                    warnings_log.extend(result['warnings'])
                    trial_rows.extend(result['trials'])
            for name, p in [('constante_prevalencia_treino', float(train.alvo.mean())),
                             ('sempre_majoritaria', float(train.alvo.mean() >= .5)), ('sempre_evasao', 1.)]:
                refs.append(dict(repeticao=repeat + 1, fold=fold + 1, modelo=name,
                                 **metrics(held.alvo, np.full(len(held), p), .5)))
            save(rows, out / 'cv_folds.csv')
            save(warnings_log, out / 'avisos_cv.csv')
            save(trial_rows, out / 'busca_cv.csv')
            save(refs, out / 'referencias_cv.csv')
            dump(out / 'escolhas_cv.json', choices)
    data = pd.DataFrame(rows)
    assert len(data) == 15 * len(blocks) * len(MODELS) * 2
    measures = ['f1_macro', 'f1_evasao', 'f1_classe_0', 'ap', 'roc_auc', 'brier']
    summary = data.groupby(['bloco', 'modelo', 'versao'])[measures].agg(['mean', 'std'])
    summary.columns = ['_'.join(c) for c in summary.columns]
    summary = summary.reset_index()
    save(summary, out / 'cv_resumo.csv')
    return data, summary


def plot_results(results, refs, predictions, out):
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 10, 'figure.dpi': 110})
    main = results.query("particao == 'teste' and versao == 'bruta' and regra == 'f1_macro_validacao'")
    for block in main.bloco.unique():
        data = main[main.bloco.eq(block)].set_index('modelo').loc[MODELS]
        fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout='constrained')
        data[['f1_macro', 'f1_evasao', 'f1_classe_0']].rename(index=LABELS).plot.bar(ax=axes[0], rot=15, ylim=(0, 1))
        baseline = refs.query("particao == 'teste' and modelo == 'sempre_majoritaria'").iloc[0]
        axes[0].axhline(baseline.f1_macro, color='black', linestyle=':', label='F1-macro majoritaria')
        axes[0].set_title('F1 por classe e macro'); axes[0].set_xlabel(''); axes[0].legend(fontsize=8)
        data[['ap', 'roc_auc', 'brier']].rename(index=LABELS).plot.bar(ax=axes[1], rot=15, ylim=(0, 1))
        axes[1].set_title('AP e AUC: maior; Brier: menor'); axes[1].set_xlabel('')
        fig.suptitle(block.replace('_', ' '))
        fig.savefig(out / f'metricas_{block}.png', dpi=170)
        plt.show(); plt.close(fig)
        fig, axes = plt.subplots(1, 4, figsize=(12, 3.2), layout='constrained')
        for ax, model in zip(axes, MODELS):
            r = data.loc[model]
            matrix = np.array([[r.tn, r.fp], [r.fn, r.tp]], dtype=int)
            ax.imshow(matrix, cmap='Blues')
            for i in range(2):
                for j in range(2):
                    ax.text(j, i, str(matrix[i, j]), ha='center', va='center', color='white' if matrix[i,j] > matrix.max()*.6 else 'black')
            ax.set(xticks=[0, 1], yticks=[0, 1], xlabel='Predito', ylabel='Observado', title=LABELS[model])
        fig.savefig(out / f'confusao_{block}.png', dpi=170)
        plt.show(); plt.close(fig)
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), layout='constrained')
        for model in MODELS:
            p = predictions.query('bloco == @block and modelo == @model and versao == "bruta"')
            fpr, tpr, _ = roc_curve(p.alvo, p.probabilidade)
            precision, recall, _ = precision_recall_curve(p.alvo, p.probabilidade)
            observed, mean = calibration_curve(p.alvo, p.probabilidade, n_bins=6, strategy='quantile')
            axes[0].plot(fpr, tpr, label=LABELS[model]); axes[1].plot(recall, precision)
            axes[2].plot(mean, observed, marker='o')
        axes[0].plot([0,1], [0,1], ':', color='gray'); axes[2].plot([0,1], [0,1], ':', color='gray')
        axes[1].axhline(float(p.alvo.mean()), color='gray', linestyle=':')
        axes[0].set(title='ROC', xlabel='Falsos positivos', ylabel='Sensibilidade')
        axes[1].set(title='Precisao-recall', xlabel='Recall', ylabel='Precisao')
        axes[2].set(title='Calibracao', xlabel='Probabilidade media', ylabel='Fracao observada')
        axes[0].legend(fontsize=8)
        for ax in axes: ax.set(xlim=(0,1), ylim=(0,1))
        fig.savefig(out / f'curvas_{block}.png', dpi=170)
        plt.show(); plt.close(fig)


def findings(results, choices, cv_summary):
    lines = []
    main = results.query("versao == 'bruta' and regra == 'f1_macro_validacao'")
    for block in choices.bloco.unique():
        chosen = choices[choices.bloco.eq(block)].copy()
        chosen['ordem'] = chosen.modelo.map({m:i for i,m in enumerate(MODELS)})
        winner = chosen.sort_values(['f1_macro_validacao', 'brier_validacao', 'ordem'], ascending=[False, True, True]).iloc[0].modelo
        row = main.query('particao == "teste" and bloco == @block and modelo == @winner').iloc[0]
        lines.append(f'**{block}**: selecionado na validacao, {LABELS[winner]}. No teste: F1-macro {row.f1_macro:.3f}, F1 evasao {row.f1_evasao:.3f}, AP {row.ap:.3f}, ROC-AUC {row.roc_auc:.3f}; TP={row.tp}, FP={row.fp}, FN={row.fn}, TN={row.tn}.')
        neural = main.query('particao == "teste" and bloco == @block and modelo == "mlp"').iloc[0]
        lines.append(f'MLP no teste: F1-macro {neural.f1_macro:.3f}, AP {neural.ap:.3f}, ROC-AUC {neural.roc_auc:.3f}. Resultado reportado mesmo quando inferior.')
        if cv_summary is not None:
            c = cv_summary.query('bloco == @block and modelo == @winner and versao == "bruta"').iloc[0]
            lines.append(f'Para {LABELS[winner]}, CV complementar: F1-macro {c.f1_macro_mean:.3f} +/- {c.f1_macro_std:.3f} (desvio-padrao entre folds; nao IC).')
    lines.append('A comparacao temporal e retrospectiva; os testes ja haviam sido explorados. A CV mistura coortes do desenvolvimento e nao demonstra desempenho futuro. Mais treino, limiar macro e versao principal mudaram juntos; nao isolar seu efeito.')
    return '\n\n'.join(lines)
