"""Reconstrucao temporal da UNIFESP a partir das fontes, sem alterar a base anterior."""
from pathlib import Path
import importlib.util
import re
import sys
import warnings

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'dados_brutos/UNIFESP'
OUT = ROOT / 'outputs/sobrevivencia_unifesp_09'
PRIVATE = ROOT / 'dados_processados/sobrevivencia_unifesp_09'
sys.path.insert(0, str(ROOT/'.deps_estatistica'))
spec = importlib.util.spec_from_file_location('comum_temporal', ROOT/'scripts/03_funcoes_comuns.py')
comum = importlib.util.module_from_spec(spec)
spec.loader.exec_module(comum)
COURSES = {'INTERDISCIPLINAR EM CIENCIA E TECNOLOGIA - INTEGRAL',
           'INTERDISCIPLINAR EM CIENCIA E TECNOLOGIA - NOTURNO'}


def salvar(d, name):
    (OUT/'tabelas').mkdir(parents=True, exist_ok=True)
    d.to_csv(OUT/'tabelas'/f'{name}.csv', index=False, encoding='utf-8-sig')
    return d


def data_estrita(value):
    if pd.isna(value) or str(value).strip().upper() in ['', 'NAN', 'NAT', 'NULL']:
        return pd.NaT
    s = str(value).strip()
    # O prefixo determina a ordem; ISO nunca e submetido a dayfirst=True.
    if re.fullmatch(r'\d{4}-\d{2}-\d{2}(?:[ T]\d{2}:\d{2}:\d{2}(?:\.\d+)?)?', s):
        return pd.to_datetime(s, format='ISO8601', errors='coerce')
    if re.fullmatch(r'\d{2}/\d{2}/\d{4}(?: \d{2}:\d{2}:\d{2})?', s):
        fmt = '%d/%m/%Y %H:%M:%S' if ' ' in s else '%d/%m/%Y'
        return pd.to_datetime(s, format=fmt, errors='coerce')
    return pd.NaT


def normal_col(c):
    return re.sub(r'[^A-Z0-9]', '', comum.normalizar_texto(c))


def ler(path):
    d = comum.ler_csv_robusto(path, dtype=str)
    d.columns = [normal_col(c) for c in d.columns]
    return d


def coluna(d, names, default=pd.NA):
    for name in names:
        if name in d:
            return d[name]
    return pd.Series(default, index=d.index)


def prefixo_matricula(v):
    if pd.isna(v): return ''
    m = re.match(r'^(\d+)', str(v).strip())
    return m.group(1) if m else ''


def padronizar_arquivo(path, family):
    d = ler(path)
    course = coluna(d, ['DESCRICAOCURSO', 'CURSO'])
    years = pd.to_numeric(coluna(d, ['ANOINGRESSO']), errors='coerce')
    mask = course.map(comum.normalizar_texto).isin(COURSES) & years.between(2014, 2024)
    d, course, years = d[mask].copy(), course[mask], years[mask]
    result = pd.DataFrame(index=d.index)
    result['curso'] = course.map(comum.normalizar_texto)
    result['ano_ingresso'] = years.astype(int)
    result['nome'] = coluna(d, ['NOME']).map(comum.normalizar_texto)
    result['matricula'] = coluna(d, ['MATRICULA', 'MATRICULADESCARACTERIZADA']).map(comum.normalizar_texto)
    result['prefixo'] = result.matricula.map(prefixo_matricula)
    result['cpf'] = coluna(d, ['CPFDESCARACTERIZADO']).map(comum.normalizar_texto)
    result['situacao_original'] = coluna(d, ['SITUACAOALUNO', 'SITUACAOACADEMICA']).map(comum.fix_mojibake)
    result['status'] = result.situacao_original.map(comum.padronizar_status)
    result['saida_texto'] = coluna(d, ['DATASAIDA'])
    result['extracao_texto'] = coluna(d, ['DTEXTRACAO'])
    result['data_saida'] = pd.to_datetime(result.saida_texto.map(data_estrita))
    result['data_extracao'] = pd.to_datetime(result.extracao_texto.map(data_estrita))
    result['arquivo'] = str(path.relative_to(RAW))
    result['linha_csv'] = d.index+2
    result['familia'] = family
    result['chave_nome'] = [comum.chave_hash(n, c, y) for n,c,y in zip(result.nome, result.curso, result.ano_ingresso)]
    result['chave_mascara'] = [comum.chave_hash(m, p, c, y) for m,p,c,y in zip(result.matricula, result.cpf, result.curso, result.ano_ingresso)]
    if family == 'ingressantes':
        result['id_aluno'] = [comum.chave_hash('UNIFESP', n, m, c, y, prefixo='UNIFESP_')
                              for n,m,c,y in zip(result.nome,result.matricula,result.curso,result.ano_ingresso)]
    return result.reset_index(drop=True)


def carregar_fontes():
    parts, inv = [], []
    definitions = [('ingressantes', RAW/'ingressantes', 'discentes_ingressantes_*.csv'),
                   ('situacao', RAW/'complementares', 'sit_academica_*_semestre_*.csv'),
                   ('perfil', RAW/'complementares', 'info_compl_*_semestre_*.csv')]
    for family, folder, pattern in definitions:
        for p in sorted(folder.glob(pattern)):
            d = padronizar_arquivo(p, family)
            parts.append(d)
            inv.append(dict(arquivo=str(p.relative_to(RAW)), familia=family, n_bct=len(d),
                ano_ingresso_min=d.ano_ingresso.min(), ano_ingresso_max=d.ano_ingresso.max(),
                extracao_min=d.data_extracao.min(), extracao_max=d.data_extracao.max(),
                saida_min=d.data_saida.min(), saida_max=d.data_saida.max(),
                saidas_preenchidas=int(d.saida_texto.notna().sum()),
                saidas_nao_parseadas=int((d.saida_texto.notna() & d.data_saida.isna()).sum()),
                extracoes_ausentes=int(d.data_extracao.isna().sum()),
                saidas_apos_extracao=int((d.data_saida.dt.normalize()>d.data_extracao.dt.normalize()).sum())))
    return pd.concat(parts, ignore_index=True), pd.DataFrame(inv)


def vincular(raw):
    previous = pd.read_csv(ROOT/'dados_processados/base_final/base_comparativa_enriquecida_curriculo_2014_2024.csv', low_memory=False)
    previous = previous[previous.instituicao.eq('UNIFESP')].copy()
    ing = raw[raw.familia.eq('ingressantes') & raw.id_aluno.isin(previous.id_aluno)].copy()
    assert ing.id_aluno.nunique() == len(previous) == 3393
    keys = ing[['chave_nome','id_aluno','prefixo']].drop_duplicates()
    valid = keys.groupby('chave_nome').id_aluno.nunique().eq(1)
    keys = keys[keys.chave_nome.isin(valid[valid].index)]
    sit = raw[raw.familia.eq('situacao')].drop(columns='id_aluno').merge(keys, on='chave_nome', how='left', suffixes=('','_ingresso'), validate='many_to_one')
    compatible = sit.prefixo.eq(sit.prefixo_ingresso) & sit.prefixo.ne('')
    sit['linkage'] = np.where(sit.id_aluno.notna() & compatible, 'nome_curso_ano_prefixo_concordantes', 'sem_vinculo_seguro')
    sit.loc[~compatible, 'id_aluno'] = pd.NA
    bridge = sit[sit.id_aluno.notna() & sit.cpf.ne('')][['chave_mascara','id_aluno']].drop_duplicates()
    n = bridge.groupby('chave_mascara').id_aluno.nunique()
    bridge = bridge[bridge.chave_mascara.isin(n[n.eq(1)].index)]
    profile = raw[raw.familia.eq('perfil')].drop(columns='id_aluno').merge(bridge, on='chave_mascara', how='left', validate='many_to_one')
    profile['linkage'] = np.where(profile.id_aluno.notna(), 'ponte_matricula_cpf_curso_ano_unica', 'sem_vinculo_seguro')
    ing['linkage'] = 'identificador_ingresso'
    obs = pd.concat([ing, sit, profile], ignore_index=True)
    coverage = obs.groupby(['familia','linkage'], dropna=False).agg(registros=('status','size'), vinculos=('id_aluno','nunique')).reset_index()
    return previous, obs, coverage


def resumir_vinculo(g):
    observed = g[g.data_extracao.notna()].copy().sort_values(['data_extracao','familia','arquivo','linha_csv'], kind='stable')
    base = dict(id_aluno=g.id_aluno.iloc[0], ano_ingresso=int(g.ano_ingresso.iloc[0]),
                n_observacoes=len(g), n_fontes=g.arquivo.nunique())
    if observed.empty:
        return dict(**base, motivo='sem_extracao', elegivel=False)
    last_day = observed.data_extracao.max().normalize()
    last = observed[observed.data_extracao.dt.normalize().eq(last_day)]
    statuses = set(last.status)
    state = last.status.iloc[-1]
    terminals = observed[observed.status.isin(['evasao','conclusao'])]
    invalid = observed.data_saida.notna() & (observed.data_saida.dt.normalize()>observed.data_extracao.dt.normalize())
    negative = observed.data_saida.notna() & observed.data_saida.dt.year.lt(observed.ano_ingresso)
    valid_events = observed[observed.status.isin(['evasao','conclusao']) & observed.data_saida.notna() & ~invalid & ~negative]
    kinds = set(terminals.status)
    valid_dates = valid_events[valid_events.status.eq(state)].data_saida.dt.normalize().drop_duplicates()
    active = observed[observed.status.eq('censura')]
    latest_date = valid_dates.max() if len(valid_dates) else pd.NaT
    active_after = pd.notna(latest_date) and (active.data_extracao.dt.normalize()>latest_date).any()
    extract_before_entry = last_day.year < base['ano_ingresso']
    reason = 'incluido'
    if len(statuses) != 1: reason = 'status_discordantes_na_ultima_extracao'
    elif len(kinds) > 1: reason = 'mais_de_um_tipo_terminal'
    elif state == 'ambigua': reason = 'situacao_ambigua'
    elif state == 'censura' and len(terminals): reason = 'ativo_apos_registro_terminal'
    elif state in ['evasao','conclusao'] and not len(valid_dates):
        reason = 'evento_com_data_invalida' if terminals.saida_texto.notna().any() else 'evento_sem_data'
    elif len(valid_dates)>1: reason = 'datas_de_saida_discordantes'
    elif active_after: reason = 'ativo_observado_apos_data_de_saida'
    elif extract_before_entry: reason = 'extracao_antes_do_ingresso'
    # Uma data posterior a sua propria extracao nunca e usada como evento.
    end = latest_date if state in ['evasao','conclusao'] else last_day
    upper = terminals.data_extracao.min().normalize() if len(terminals) else pd.NaT
    lower = active.loc[active.data_extracao.le(upper),'data_extracao'].max() if pd.notna(upper) else pd.NaT
    return dict(**base, status_temporal=state, situacao_temporal=' | '.join(sorted(set(last.situacao_original))),
        data_ultima_observacao=last_day, data_saida_validada=latest_date, data_fim=end,
        fonte_ultima=' | '.join(sorted(set(last.arquivo))),
        fontes_evento=' | '.join(sorted(set(valid_events.loc[valid_events.status.eq(state),'arquivo']))),
        n_datas_validas=len(valid_dates), n_saida_apos_extracao=int(invalid.sum()),
        n_saida_antes_ingresso=int(negative.sum()), n_tipos_terminais=len(kinds),
        ativo_apos_saida=active_after, limite_inferior_evento=lower, limite_superior_evento=upper,
        motivo=reason, elegivel=reason=='incluido')


def auditar():
    from bct_cobertura_temporal import diagnosticar_fontes
    raw, inventory = carregar_fontes()
    previous, obs, coverage = vincular(raw)
    linked = obs[obs.id_aluno.notna()].copy()
    result = pd.DataFrame([resumir_vinculo(g) for _,g in linked.groupby('id_aluno', sort=True)])
    old = previous[['id_aluno','status_padronizado','situacao_original','turno','ano_evento','semestre_evento','precisao_data_evento']]
    result = result.merge(old, on='id_aluno', validate='one_to_one')
    assert len(result) == 3393
    diagnosticar_fontes(raw, result, obs)
    salvar(inventory, '01_inventario_fontes')
    salvar(coverage, '02_vinculacao_fontes')
    salvar(result.groupby(['status_padronizado','status_temporal','motivo'],dropna=False).size().reset_index(name='n'), '03_fluxo_elegibilidade')
    salvar(result.groupby(['ano_ingresso','status_temporal','motivo'],dropna=False).size().reset_index(name='n'), '04_perdas_por_coorte')
    savecols = ['id_aluno','familia','arquivo','linha_csv','situacao_original','status','saida_texto','data_saida','extracao_texto','data_extracao','linkage']
    PRIVATE.mkdir(parents=True,exist_ok=True)
    linked[savecols].to_csv(PRIVATE/'observacoes_temporais_restritas.csv',index=False,encoding='utf-8-sig')
    result.to_csv(PRIVATE/'auditoria_temporal_todos_vinculos.csv',index=False,encoding='utf-8-sig')
    missing = result[result.status_padronizado.eq('evasao') & result.precisao_data_evento.eq('sem_ponte_com_situacao')]
    salvar(missing.groupby(['status_temporal','motivo'],dropna=False).size().reset_index(name='n'), '05_auditoria_evasoes_antes_sem_ponte')
    return result, linked, inventory


def construir_tempos(audit):
    from bct_cobertura_temporal import origens_documentadas
    b = audit.copy()
    b['semestre_ingresso'] = 1
    b['fundamento_semestre'] = 'confirmado_pela_pesquisadora_2026_09_29'
    origins = origens_documentadas()
    b = b.merge(origins, on='ano_ingresso', how='left', validate='many_to_one')
    b['origem_referencia'] = pd.to_datetime(b.origem_referencia)
    assert b.origem_referencia.notna().all()
    b['origem_menos_30_dias'] = b.origem_referencia-pd.Timedelta(days=30)
    b['origem_mais_30_dias'] = b.origem_referencia+pd.Timedelta(days=30)
    b['evento'] = b.status_temporal.map({'censura':0,'evasao':1,'conclusao':2}).astype('Int64')
    b['tempo_anos'] = (b.data_fim-b.origem_referencia).dt.days/365.25
    b['tempo_origem_menos_30'] = (b.data_fim-b.origem_menos_30_dias).dt.days/365.25
    b['tempo_origem_mais_30'] = (b.data_fim-b.origem_mais_30_dias).dt.days/365.25
    # Janeiro e mantido apenas como diagnostico da convencao anterior.
    b['tempo_origem_janeiro_diagnostico'] = (b.data_fim-pd.to_datetime(b.ano_ingresso.astype(str)+'-01-01')).dt.days/365.25
    b['tempo_invalido'] = b.tempo_anos.lt(0) | b.tempo_anos.isna()
    b.loc[b.elegivel & b.tempo_invalido,'motivo'] = 'tempo_invalido'
    b.loc[b.tempo_invalido,'elegivel'] = False
    d = b[b.elegivel].copy()
    assert d.evento.notna().all() and d.tempo_anos.ge(0).all()
    assert d.tempo_origem_mais_30.ge(0).all(), 'Sensibilidade necessita amostra comum com tempos validos'
    assert d.id_aluno.is_unique
    d.to_csv(PRIVATE/'base_temporal_datavel_unifesp_2014_2024.csv',index=False,encoding='utf-8-sig')
    b.to_csv(PRIVATE/'auditoria_temporal_todos_vinculos.csv',index=False,encoding='utf-8-sig')
    flows = []
    for field in ['status_padronizado','status_temporal','ano_ingresso','turno']:
        t=b.groupby(field,dropna=False).agg(n_total=('id_aluno','size'), n_incluido=('elegivel','sum')).reset_index().rename(columns={field:'categoria'})
        t['variavel']=field
        t['n_excluido']=t.n_total-t.n_incluido
        t['pct_incluido']=100*t.n_incluido/t.n_total
        flows.append(t)
    salvar(pd.concat(flows,ignore_index=True), '06_selecao_amostra_datavel')
    changes=b.groupby(['status_padronizado','status_temporal']).size().reset_index(name='n')
    salvar(changes, '07_mudancas_status_por_extracao')
    follow=b[b.status_temporal.eq('censura')].groupby(['data_ultima_observacao','motivo']).size().reset_index(name='n')
    salvar(follow, '08_datas_censura_verificadas')
    return b,d


def intervalos_sem_data(b):
    d = b[b.motivo.eq('evento_sem_data')].copy()
    d['limite_inferior_evento'] = pd.to_datetime(d.limite_inferior_evento).fillna(d.origem_referencia).dt.normalize()
    d['limite_inferior_evento'] = d[['limite_inferior_evento','origem_referencia']].max(axis=1)
    d['limite_superior_evento'] = pd.to_datetime(d.limite_superior_evento).dt.normalize()
    d['intervalo_valido'] = d.limite_superior_evento.notna() & d.limite_superior_evento.ge(d.limite_inferior_evento)
    d['tempo_inicio_intervalo'] = (d.limite_inferior_evento-d.origem_referencia).dt.days/365.25
    d['tempo_fim_intervalo'] = (d.limite_superior_evento-d.origem_referencia).dt.days/365.25
    d['largura_intervalo_anos'] = d.tempo_fim_intervalo-d.tempo_inicio_intervalo
    d.to_csv(PRIVATE/'eventos_sem_data_intervalos_restritos.csv',index=False,encoding='utf-8-sig')
    report=d.groupby(['status_temporal','intervalo_valido'],dropna=False).agg(n=('id_aluno','size'),
        largura_mediana_anos=('largura_intervalo_anos','median'), largura_max_anos=('largura_intervalo_anos','max')).reset_index()
    salvar(report, '09_intervalos_eventos_sem_data')
    return d[d.intervalo_valido].copy()


def step_at(times, values, at, initial):
    ix = np.searchsorted(np.asarray(times), np.asarray(at), side='right')-1
    return np.where(ix>=0, np.asarray(values)[np.maximum(ix,0)], initial)


def ic_loglog(s, se):
    s,se=np.asarray(s),np.asarray(se)
    low,high=np.full(s.shape,np.nan),np.full(s.shape,np.nan)
    ok=(s>0)&(s<1)&np.isfinite(se)
    v=se[ok]/(s[ok]*np.abs(np.log(s[ok])))
    z=np.log(-np.log(s[ok]))
    low[ok]=np.exp(-np.exp(z+1.959963984540054*v))
    high[ok]=np.exp(-np.exp(z-1.959963984540054*v))
    return low,high


def estimar(d, name, column='tempo_anos'):
    from statsmodels.duration.survfunc import SurvfuncRight,CumIncidenceRight
    time=d[column].to_numpy(float)
    status=d.evento.to_numpy(int)
    assert np.isfinite(time).all() and (time>=0).all()
    assert set(status).issubset({0,1,2}) and 1 in status and 2 in status
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        sf=SurvfuncRight(time,(status>0).astype(int))
        # Pesos unitarios preservam AJ e desativam a variancia nao usada nesta entrega.
        aj=CumIncidenceRight(time,status,freq_weights=np.ones(len(time)))
    grid=aj.times
    s=step_at(sf.surv_times,sf.surv_prob,grid,1.)
    se=step_at(sf.surv_times,sf.surv_prob_se,grid,0.)
    lo,hi=ic_loglog(s,se)
    n_risk=np.array([(time>=t).sum() for t in grid])
    counts=pd.DataFrame({'tempo':time,'evento':status}).groupby(['tempo','evento']).size().unstack(fill_value=0).reindex(index=grid,columns=[0,1,2],fill_value=0)
    t=pd.DataFrame({'cenario':name,'tempo_anos':grid,'n_inicial':len(d),'n_risco':n_risk,
        'censuras_no_tempo':counts[0].to_numpy(),'evasoes_no_tempo':counts[1].to_numpy(),
        'conclusoes_no_tempo':counts[2].to_numpy(),'sem_saida_KM':s,'KM_IC95_inf':lo,'KM_IC95_sup':hi,
        'incidencia_evasao':aj.cinc[0],'incidencia_conclusao':aj.cinc[1]})
    np.testing.assert_allclose(t.sem_saida_KM+t.incidencia_evasao+t.incidencia_conclusao,1,atol=1e-10)
    assert np.diff(t.sem_saida_KM).max(initial=0)<=1e-10
    assert np.diff(t.incidencia_evasao).min(initial=0)>=-1e-10
    assert np.diff(t.incidencia_conclusao).min(initial=0)>=-1e-10
    horizon=[]
    for h in [1.,3.,4.,5.]:
        support=(time>=h).sum()
        values={}
        for c,initial in [('sem_saida_KM',1.),('incidencia_evasao',0.),('incidencia_conclusao',0.),('KM_IC95_inf',np.nan),('KM_IC95_sup',np.nan)]:
            values[c]=float(step_at(grid,t[c],[h],initial)[0]) if h<=time.max() else np.nan
        horizon.append(dict(cenario=name,horizonte_anos=h,n=len(d),n_risco=int(support),
            suporte_pequeno=bool(support<20), **values))
    return t,pd.DataFrame(horizon),dict(cenario=name,n=len(d),evasao=int((status==1).sum()),
        conclusao=int((status==2).sum()),censura=int((status==0).sum()),
        tempo_max=float(time.max()),avisos='; '.join(str(x.message) for x in caught))


def analisar(b, d, intervals):
    scenarios=[('datavel_origem_letiva',d,'tempo_anos'),
               ('datavel_origem_30_dias_antes',d,'tempo_origem_menos_30'),
               ('datavel_origem_30_dias_depois',d,'tempo_origem_mais_30')]
    for turn,g in d.groupby('turno',sort=True):
        scenarios.append(('datavel_turno_'+turn,g,'tempo_anos'))
    for label,field in [('eventos_sem_data_inicio_intervalo','tempo_inicio_intervalo'),
                        ('eventos_sem_data_fim_intervalo','tempo_fim_intervalo')]:
        add=intervals.copy();add['tempo_anos']=add[field]
        combined=pd.concat([d,add],ignore_index=True)
        assert combined.id_aluno.is_unique
        scenarios.append((label,combined,'tempo_anos'))
    curves,horizons,configs=[],[],[]
    for name,frame,column in scenarios:
        t,h,meta=estimar(frame,name,column)
        curves.append(t);horizons.append(h);configs.append(meta)
    return (salvar(pd.concat(curves,ignore_index=True),'10_curvas_KM_AJ'),
            salvar(pd.concat(horizons,ignore_index=True),'11_estimativas_horizontes'),
            salvar(pd.DataFrame(configs),'12_cenarios_e_avisos'))


def figura(fig,name):
    (OUT/'figuras').mkdir(parents=True,exist_ok=True)
    fig.tight_layout()
    for ext in ['png','pdf']: fig.savefig(OUT/'figuras'/f'{name}.{ext}',dpi=160,bbox_inches='tight')
    return fig


def graficos(curves,d):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    out=[]
    base=curves[curves.cenario.eq('datavel_origem_letiva')]
    colors={'sem_saida_KM':'#276c79','incidencia_evasao':'#b84648','incidencia_conclusao':'#318061'}
    labels={'sem_saida_KM':'Sem evasão ou conclusão','incidencia_evasao':'Evasão','incidencia_conclusao':'Conclusão'}
    def setup(ax,title):
        ax.set(xlim=(0,8),ylim=(0,1),xlabel='Anos desde a referência letiva da coorte',ylabel='Probabilidade estimada',title=title)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(alpha=.18)
    def draw(ax,g,col,label,color=None,style='-'):
        initial=1. if col=='sem_saida_KM' else 0.
        ax.step(np.r_[0,g.tempo_anos],np.r_[initial,g[col]],where='post',label=label,color=color,linestyle=style)
    fig,ax=plt.subplots(figsize=(10,5.2))
    setup(ax,'Kaplan–Meier: permanência sem saída do BCT | amostra datável')
    draw(ax,base,'sem_saida_KM',f'KM (n={len(d):,})',colors['sem_saida_KM'])
    ax.fill_between(base.tempo_anos,base.KM_IC95_inf,base.KM_IC95_sup,step='post',color=colors['sem_saida_KM'],alpha=.18,label='IC95% pontual')
    ticks=np.arange(0,9,2)
    risk=[int(d.tempo_anos.ge(t).sum()) for t in ticks]
    ax.set_xticks(ticks,[f'{t}\n{n}' for t,n in zip(ticks,risk)])
    ax.set_xlabel('Anos-calendário; segunda linha: vínculos em risco antes do tempo indicado')
    tail=base.loc[base.n_risco.lt(20),'tempo_anos']
    if not tail.empty and tail.min()<8:
        ax.axvspan(tail.min(),8,color='#777777',alpha=.10,label='Menos de 20 em risco')
    ax.legend();out.append(figura(fig,'01_KM_saida_composta'))
    fig,ax=plt.subplots(figsize=(10,5))
    setup(ax,'Saídas concorrentes do BCT | mesma amostra datável')
    for col in ['incidencia_evasao','incidencia_conclusao']: draw(ax,base,col,labels[col],colors[col])
    ax.legend();out.append(figura(fig,'02_AJ_evasao_conclusao'))
    fig,axes=plt.subplots(1,2,figsize=(12,4.6))
    for ax,col in zip(axes,['incidencia_evasao','incidencia_conclusao']):
        setup(ax,labels[col]+' por turno')
        for turn,color in [('integral','#276c79'),('noturno','#b36533')]:
            g=curves[curves.cenario.eq('datavel_turno_'+turn)]
            draw(ax,g,col,turn.capitalize(),color)
        ax.legend()
    fig.suptitle('Comparação descritiva, sem ajuste por coorte ou perfil',y=1.02)
    out.append(figura(fig,'03_AJ_turnos'))
    fig,axes=plt.subplots(1,2,figsize=(12,4.6))
    for ax,col in zip(axes,['sem_saida_KM','incidencia_evasao']):
        setup(ax,labels[col]+': sensibilidade à origem')
        ax.set_xlabel('Anos-calendário sob cada convenção de ingresso')
        draw(ax,base,col,'Referência letiva por coorte','#276c79')
        for name,label,color in [('datavel_origem_30_dias_antes','30 dias antes','#8961a9'),
                                 ('datavel_origem_30_dias_depois','30 dias depois','#b36533')]:
            g=curves[curves.cenario.eq(name)]
            draw(ax,g,col,label,color,'--')
        ax.legend(fontsize=9)
    fig.suptitle('Mesma amostra; deslocamentos hipotéticos, não datas individuais nem IC',y=1.02)
    out.append(figura(fig,'04_sensibilidade_origem'))
    fig,ax=plt.subplots(figsize=(10,5))
    setup(ax,'Evasão: sensibilidade às saídas conhecidas sem data')
    draw(ax,base,'incidencia_evasao','Somente amostra datável','#276c79')
    for name,label,color in [('eventos_sem_data_inicio_intervalo','Sem data: evento no início do intervalo','#b84648'),
                             ('eventos_sem_data_fim_intervalo','Sem data: evento no fim do intervalo','#8961a9')]:
        draw(ax,curves[curves.cenario.eq(name)],'incidencia_evasao',label,color,'--')
    ax.legend(fontsize=9)
    fig.text(.5,-.015,'Cenários hipotéticos, não datas recuperadas nem intervalos de confiança.',ha='center',fontsize=9)
    out.append(figura(fig,'05_sensibilidade_eventos_sem_data'))
    first=pd.read_csv(OUT/'tabelas/18_cobertura_primeiro_ano.csv')
    first['evasao_conhecida']=first.evasao_datada+first.evasao_intervalo
    first['conclusao_conhecida']=first.conclusao_datada+first.conclusao_intervalo
    fig,ax=plt.subplots(figsize=(10,5.5))
    bottom=np.zeros(len(first))
    for col,label,color in [
        ('evasao_conhecida','Evasão localizada até um ano','#b84648'),
        ('conclusao_conhecida','Conclusão localizada até um ano','#318061'),
        ('sem_saida_ate_um_ano_registro_coerente','Sem saída até um ano, segundo registros coerentes','#276c79'),
        ('indeterminado','Desfecho no primeiro ano indeterminado','#d6a64f')]:
        values=first[col]/first.n_total
        ax.bar(first.ano_ingresso.astype(str),values,bottom=bottom,color=color,label=label)
        bottom+=values
    assert np.allclose(bottom,1), 'Figura precisa incluir novas categorias de primeiro ano'
    ax.set(ylim=(0,1),ylabel='Proporção dos vínculos',xlabel='Coorte de ingresso; segunda linha: total de vínculos',
           title='Cobertura do primeiro ano | universo completo, não apenas amostra datável')
    ax.set_xticks(range(len(first)),[f'{y}\n{n}' for y,n in zip(first.ano_ingresso,first.n_total)])
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(loc='upper center',bbox_to_anchor=(.5,-.19),frameon=False,fontsize=9)
    out.append(figura(fig,'06_cobertura_primeiro_ano'))
    return out


def validar(b,obs,curves):
    assert len(b)==3393 and b.id_aluno.is_unique
    assert b.semestre_ingresso.eq(1).all()
    g=b[b.elegivel]
    assert g.data_fim.notna().all() and g.tempo_anos.ge(0).all()
    assert g.loc[g.evento.eq(0),'data_fim'].eq(g.loc[g.evento.eq(0),'data_ultima_observacao']).all()
    assert g.loc[g.evento.gt(0),'data_saida_validada'].notna().all()
    assert g.tempo_origem_mais_30.le(g.tempo_anos).all()
    assert g.tempo_origem_menos_30.ge(g.tempo_anos).all()
    assert not b.loc[b.motivo.eq('evento_sem_data'),'evento'].eq(0).any()
    for row in g[g.evento.gt(0)].itertuples():
        o=obs[obs.id_aluno.eq(row.id_aluno)]
        confirmed=o.data_saida.dt.normalize().eq(row.data_saida_validada) & o.data_extracao.dt.normalize().ge(row.data_saida_validada)
        assert confirmed.any(), 'Evento sem confirmacao temporal coerente'
    np.testing.assert_allclose(curves.sem_saida_KM+curves.incidencia_evasao+curves.incidencia_conclusao,1,atol=1e-10)
    return dict(vinculos=3393,dataveis=int(b.elegivel.sum()),excluidos=int((~b.elegivel).sum()),
                datas_confirmadas=True,censuras_por_extracao=True,identidade_KM_AJ=True)


def resumo(b,h,configs):
    counts=b.groupby(['status_temporal','motivo']).size()
    main=configs[configs.cenario.eq('datavel_origem_letiva')].iloc[0]
    changed=int(b.status_padronizado.ne(b.status_temporal).sum())
    dated=b[b.elegivel]
    early=int((dated.evento.gt(0)&dated.tempo_anos.lt(1)).sum())
    risk8=int(dated.tempo_anos.ge(8).sum())
    def inteiro(v): return f'{int(v):,}'.replace(',','.')
    def percentual(v): return f'{100*v:.1f}%'.replace('.',',')
    names={'datavel_origem_letiva':'Amostra datável, referência letiva por coorte',
           'datavel_origem_30_dias_antes':'Mesma amostra, origem 30 dias antes',
           'datavel_origem_30_dias_depois':'Mesma amostra, origem 30 dias depois',
           'datavel_turno_integral':'Turno integral',
           'datavel_turno_noturno':'Turno noturno',
           'eventos_sem_data_inicio_intervalo':'Saídas sem data acrescentadas no início do intervalo',
           'eventos_sem_data_fim_intervalo':'Saídas sem data acrescentadas no fim do intervalo'}
    reasons={'situacao_ambigua':'situação ambígua',
             'ativo_apos_registro_terminal':'ativo após registro de saída',
             'evento_sem_data':'saída sem data',
             'ativo_observado_apos_data_de_saida':'ativo observado depois da data de saída',
             'evento_com_data_invalida':'saída com data inválida'}
    statuses={'evasao':'Evasão','conclusao':'Conclusão','censura':'Censura','ambigua':'Ambígua'}
    lines=['# Análise de sobrevivência: UNIFESP', '',
        f'Universo: {inteiro(len(b))} vínculos, ingresso 2014–2024. Entrada no primeiro semestre confirmada pela pesquisadora.',
        f'Amostra datável: {inteiro(main.n)}; evasões: {inteiro(main.evasao)}; conclusões: {inteiro(main.conclusao)}; censuras: {inteiro(main.censura)}.',
        f'{changed} situações diferem da base anterior após ordenação pela extração real. A base anterior não foi sobrescrita.',
        'Origem: referência letiva por coorte, corroborada nas quatro UCs iniciais; não é o dia individual de matrícula. Calendários distinguem calouros e veteranos em 2021–2023. Acompanhamento individual, não universal até 2026.', '',
        '## Exclusões e seleção', '']
    for (st,reason),n in counts.items():
        if reason!='incluido':
            unit='vínculo' if n==1 else 'vínculos'
            lines.append(f'- {statuses.get(st,st)}: {reasons.get(reason,reason)}, {inteiro(n)} {unit}.')
    lines+=['', 'Entre os vínculos classificados por sua última extração:']
    for st in ['evasao','conclusao','censura']:
        selected=b[b.status_temporal.eq(st)]
        lines.append(f'- {statuses[st]}: entram {inteiro(selected.elegivel.sum())} de {inteiro(len(selected))} ({percentual(selected.elegivel.mean())}).')
    lines+=['', 'Essa diferença de inclusão é uma limitação central: as curvas não representam, sem validação adicional, os 3.393 ingressantes.',
        'As mudanças de status e os motivos de exclusão estão separados nas tabelas 03, 06 e 07; não se devem misturar os denominadores desta reconstrução com os da base anterior.']
    lines+=['', '## Curvas e sensibilidades', '',
        'Kaplan–Meier descreve ausência de evasão/conclusão. Aalen–Johansen separa as duas saídas concorrentes.',
        'Os percentuais abaixo são condicionados à construção e à amostra de cada cenário; não validam riscos para todos os ingressantes.']
    for row in h[h.horizonte_anos.eq(4)].itertuples():
        lines.append(f'- {names.get(row.cenario,row.cenario)}: aos 4 anos, sem saída {percentual(row.sem_saida_KM)}, evasão {percentual(row.incidencia_evasao)}, conclusão {percentual(row.incidencia_conclusao)}; n inicial={inteiro(row.n)}, em risco={inteiro(row.n_risco)}.')
    lines+=['', '## Limites para levar ao orientador', '',
        '- Datas faltam de forma desigual por desfecho; não assumir seleção aleatória ou interpretar a curva datável como a coorte completa.',
        '- A extração comprova observação naquele momento, não acompanhamento contínuo sem lacunas. Há censuras em anos diferentes.',
        '- Os cenários para eventos sem data são hipóteses sobre intervalos, não novas datas observadas.',
        '- A mudança de origem também altera as estimativas de modo relevante. Conhecer o semestre não equivale a conhecer o dia de ingresso.',
        f'- Na amostra datável, há {early} saídas antes de um ano desde a referência letiva. Janeiro produzia artificialmente zero saídas nessa janela. Entretanto, nenhuma saída dos arquivos de situação ocorre no mesmo ano civil do ingresso: a mudança de origem não resolve essa lacuna de cobertura.',
        f'- A cauda das curvas tem poucos vínculos em risco. Aos 8 anos, a referência tem {risk8}; esse trecho exige cautela adicional.',
        '- A data de saída é administrativa. Não identifica necessariamente quando o estudante parou de frequentar o curso. O padrão de cobertura sugere seleção dos registros, mas o filtro de extração não foi confirmado pela instituição.',
        '- Cox não foi ajustado; mais complexidade estatística não corrige a seleção por disponibilidade de datas.',
        '- O tempo é calendário, não semestres letivos cursados; não desconta pandemia ou trancamentos.',
        '- Microdados temporais são pseudonimizados e não devem ser publicados.', '',
        'Referências: protocolo e links no notebook 09. Dados e tabelas anteriores preservados.', '',
        '## Onde consultar', '',
        '- Notebook executado: `notebooks/09_sobrevivencia_exploratoria_unifesp.ipynb`.',
        '- Tabelas e figuras: `outputs/sobrevivencia_unifesp_09/`.',
        '- Base temporal e auditoria de uso local: `dados_processados/sobrevivencia_unifesp_09/`.',
        '- Reexecução e leitura das colunas: `docs/LEIA_ME_sobrevivencia_09.md`.']
    text='\n'.join(lines)+'\n'
    coverage=pd.read_csv(OUT/'tabelas/18_cobertura_primeiro_ano.csv')
    n_unknown=int(coverage.indeterminado.sum())
    n_early=int((coverage.evasao_datada+coverage.evasao_intervalo).sum())
    text+=f'\n## Cobertura do primeiro ano\n\nEntre os {len(b):,} vínculos: {n_early} evasões localizadas até um ano e {n_unknown} desfechos nessa janela indeterminados. As frações descritivas compatíveis vão de {n_early/len(b):.1%} a {(n_early+n_unknown)/len(b):.1%}, sob classificação válida dos demais registros. Essa faixa conservadora não é IC, estimativa KM nem prova de cobertura completa. Ver tabela 18.\n'
    (OUT/'resumo_sobrevivencia_09.md').write_text(text,encoding='utf-8')
    return text
