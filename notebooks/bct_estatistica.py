"""Estatistica exploratoria: associacao condicional, nao efeito causal."""
from pathlib import Path
import sys
import hashlib
import itertools
import json
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import chi2_contingency, random_table

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / '.deps_estatistica'))
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import proportion_confint
import bct_eda as eda
import bct_socio as socio

OUT = ROOT / 'outputs/padroes_estatisticos_2026_09'
SEED = 20260926
B = 9999
STATUS = eda.STATUS
PERFIS = {'sexo_eda':'Sexo registrado', 'raca_cor_eda':'Raça/cor', 'escola_eda':'Escola de origem',
          'cota_auditada':'Cota (indicador consistente)', 'idade_faixa':'Idade no ingresso',
          'regiao_origem':'Região de origem', 'turno_auditado':'Turno',
          'auxilio_alimentacao':'Auxílio-alimentação', 'auxilio_transporte':'Auxílio-transporte',
          'auxilio_moradia':'Auxílio-moradia', 'bolsa_pesquisa':'Bolsa de pesquisa'}
EXPOSICOES = {'trabalha_bin':'Trabalha vs não trabalha', 'renda_baixa':'Renda familiar até 3 SM vs acima',
              'superior_familiar':'Algum responsável com superior completo vs nenhum'}


def csv(d,nome):
    (OUT/'tabelas').mkdir(parents=True,exist_ok=True)
    d.to_csv(OUT/'tabelas'/f'{nome}.csv',index=False,encoding='utf-8-sig')
    return d


def figsave(fig,nome):
    (OUT/'figuras').mkdir(parents=True,exist_ok=True)
    fig.tight_layout()
    for ext in ['png','pdf']:
        fig.savefig(OUT/'figuras'/f'{nome}.{ext}',dpi=160,bbox_inches='tight')
    return fig


def preparar():
    b=eda.carregar_base()
    b['cota_auditada']=b.cotista_indicador_eda.map({True:'Sim',False:'Não'}).mask(b.conflito_cota_eda)
    b['idade_faixa']=pd.cut(b.idade_ingresso,[0,19,24,29,np.inf],labels=['Até 19','20–24','25–29','30 ou mais'])
    b['turno_auditado']=socio.limpar(b.turno)
    ufs={'Norte':'AC Acre|AP Amapá|AM Amazonas|PA Pará|RO Rondônia|RR Roraima|TO Tocantins',
         'Nordeste':'AL Alagoas|BA Bahia|CE Ceará|MA Maranhão|PB Paraíba|PE Pernambuco|PI Piauí|RN Rio Grande do Norte|SE Sergipe',
         'Centro-Oeste':'DF Distrito Federal|GO Goiás|MT Mato Grosso|MS Mato Grosso do Sul',
         'Sudeste':'ES Espírito Santo|MG Minas Gerais|RJ Rio de Janeiro|SP São Paulo',
         'Sul':'PR Paraná|RS Rio Grande do Sul|SC Santa Catarina'}
    reg={}
    for r,states in ufs.items():
        for state in states.split('|'):
            sigla,nome=state.split(' ',1)
            reg[eda.normalizar(sigla)]=r; reg[eda.normalizar(nome)]=r
    b['regiao_origem']=b.uf_origem.map(eda.normalizar).map(reg)
    for c in ['auxilio_alimentacao','auxilio_transporte','auxilio_moradia','bolsa_pesquisa']:
        b[c]=b[c].map(eda.normalizar).map({'TRUE':'Sim','FALSE':'Não','T':'Sim','F':'Não','SIM':'Sim','NAO':'Não'})
    return b


def teste_estratificado(d,x,y='status_padronizado',estrato='ano_ingresso',simulacoes=B,seed=SEED):
    """Soma de Pearson por estrato; Monte Carlo condicional as margens observadas."""
    z=d[[x,y,estrato]].dropna().reset_index(drop=True)
    rng=np.random.default_rng(seed)
    sim=np.zeros(simulacoes); obs=0.; n_efetivo=0; estratos=0; raras=0; celulas=0
    for _,g in z.groupby(estrato,observed=True):
        tab=pd.crosstab(g[x],g[y]).to_numpy(dtype=int)
        if min(tab.shape)<2: continue
        exp=np.outer(tab.sum(axis=1),tab.sum(axis=0))/tab.sum()
        obs+=float(((tab-exp)**2/exp).sum())
        amostras=random_table.rvs(tab.sum(axis=1),tab.sum(axis=0),size=simulacoes,random_state=rng)
        sim+=((amostras-exp)**2/exp).sum(axis=(1,2))
        n_efetivo+=int(tab.sum()); estratos+=1
        raras+=int((exp<5).sum()); celulas+=exp.size
    pooled=pd.crosstab(z[x],z[y]).to_numpy(dtype=int)
    v=np.nan
    if pooled.size and min(pooled.shape)>1:
        n=pooled.sum(); r,k=pooled.shape
        chi=chi2_contingency(pooled,correction=False).statistic
        den=min(r-1-(r-1)**2/(n-1),k-1-(k-1)**2/(n-1))
        if den>0: v=np.sqrt(max(0,chi/n-(r-1)*(k-1)/(n-1))/den)
    p=(1+int((sim>=obs-1e-10).sum()))/(simulacoes+1) if estratos else np.nan
    return dict(n_informado=len(z),n_testado=n_efetivo,estratos=estratos,estatistica=obs,
                p_mc=p,erro_mc=np.sqrt(p*(1-p)/(simulacoes+1)) if estratos else np.nan,
                v_cramer_agrupado=v,esperadas_menor5_pct=100*raras/celulas if celulas else np.nan,
                motivo='' if estratos else 'Sem variação suficiente dentro das coortes')


def holm(d,familia):
    d=d.copy(); d['p_holm']=np.nan
    for _,g in d.groupby(familia,dropna=False):
        idx=g.index[g.p_mc.notna()]
        if len(idx): d.loc[idx,'p_holm']=multipletests(d.loc[idx,'p_mc'],method='holm')[1]
    return d


def comparacao_ies(b):
    linhas=[]; props=[]
    cenarios={'2014_2024':b,'2014_2021':b[b.ano_ingresso.le(2021)],'status_conservador':b.copy()}
    conserv=cenarios['status_conservador']
    mask=conserv.instituicao.eq('UNIFAL') & conserv.situacao_original.map(eda.normalizar).isin(['PROCESSO_DESLIGAMENTO','APTO_COLACAO_GRAU'])
    conserv.loc[mask,'status_padronizado']='ambigua'
    for c,d in cenarios.items():
        for a,z in itertools.combinations(eda.IES,2):
            g=d[d.instituicao.isin([a,z])]
            linhas.append(dict(cenario=c,par=f'{a} / {z}',**teste_estratificado(g,'instituicao')))
        for ies,g in d.groupby('instituicao'):
            t=pd.crosstab(g.ano_ingresso,g.status_padronizado).reindex(columns=STATUS,fill_value=0)
            norm=t.div(t.sum(axis=1),axis=0)
            for status in STATUS:
                props.append(dict(cenario=c,instituicao=ies,status=status,n=int(t[status].sum()),
                                  total=len(g),percentual_bruto=100*t[status].sum()/len(g),
                                  percentual_peso_igual_coortes=100*norm[status].mean(),n_coortes=len(t)))
    return csv(holm(pd.DataFrame(linhas),'cenario'),'01_comparacao_ies'),csv(pd.DataFrame(props),'02_proporcoes_ies')


def perfis(b):
    testes=[]; cobertura=[]; freq=[]
    for ies,g in b.groupby('instituicao'):
        for c,label in PERFIS.items():
            s=socio.limpar(g[c]); d=g.assign(**{c:s})
            cobertura.append(dict(instituicao=ies,variavel=label,n=len(g),informados=int(s.notna().sum()),
                                  categorias=s.nunique(),percentual=100*s.notna().mean()))
            testes.append(dict(instituicao=ies,variavel=label,**teste_estratificado(d,c)))
            for coorte,h in [('Todas',d),*list(d.groupby('ano_ingresso'))]:
                tab=pd.crosstab(h[c].fillna('Sem informação'),h.status_padronizado).reindex(columns=STATUS,fill_value=0)
                for cat,row in tab.iterrows():
                    den=int(row.sum())
                    for st,n in row.items():
                        lo,hi=proportion_confint(int(n),den,method='wilson')
                        freq.append(dict(instituicao=ies,coorte=str(coorte),variavel=label,categoria=cat,status=st,
                                         n=int(n),denominador=den,percentual=100*n/den,ic95_inf=100*lo,ic95_sup=100*hi))
    return (csv(holm(pd.DataFrame(testes),'instituicao'),'03_testes_perfis'),
            csv(pd.DataFrame(cobertura),'04_cobertura_perfis'),csv(pd.DataFrame(freq),'05_perfis_status'))


def auditar_auxilios(b):
    """Reconfere somente datas, flags e granularidade nos questionarios UFRN."""
    ids=b.loc[b.instituicao.eq('UFRN'),'id_aluno'].str.removeprefix('UFRN_')
    partes=[]; arquivos=[]
    for p in sorted((ROOT.parent/'UFRN/socioeconomicos').glob('*.csv')):
        d=pd.read_csv(p,sep=';',dtype='string')
        d=d[d.id_discente.isin(ids)].copy()
        for target,opts in {'auxilio_alimentacao':['possui_auxilio_alimentacao','possui_bolsa_alimentacao'],
                            'auxilio_transporte':['possui_auxilio_transporte','possui_axilio_tranporte'],
                            'auxilio_moradia':['possui_auxilio_residencia_moradia'],
                            'bolsa_pesquisa':['possui_bolsa_pesquisa']}.items():
            source=next((x for x in opts if x in d),None)
            d[target]=d[source].map(eda.normalizar).map({'TRUE':1,'FALSE':0,'T':1,'F':0}) if source else np.nan
        d['ano']=pd.to_numeric(d.ano); d['periodo']=pd.to_numeric(d.periodo)
        resumo=dict(arquivo=p.name,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),n_respostas_bct=len(d),vinculos=d.id_discente.nunique())
        for c in list(PERFIS)[-4:]:
            resumo[c+'_sim']=int(d[c].eq(1).sum())
            resumo[c+'_informados']=int(d[c].notna().sum())
        arquivos.append(resumo)
        partes.append(d[['id_discente','ano','periodo',*list(PERFIS)[-4:]]])
    raw=pd.concat(partes,ignore_index=True)
    first=raw.sort_values(['ano','periodo'],kind='stable').drop_duplicates('id_discente')
    u=b[b.instituicao.eq('UFRN')][['id_aluno','ano_ingresso','semestre_ingresso']].copy()
    first['id_aluno']='UFRN_'+first.id_discente
    first=first.merge(u,on='id_aluno',validate='one_to_one')
    comparacao=first.merge(b[['id_aluno',*list(PERFIS)[-4:]]],on='id_aluno',validate='one_to_one',suffixes=('_raw','_base'))
    for c in list(PERFIS)[-4:]:
        assert comparacao[c+'_raw'].fillna(-1).eq(comparacao[c+'_base'].map({'Sim':1,'Não':0}).fillna(-1)).all()
    first['atraso_semestres']=2*(first.ano-first.ano_ingresso)+first.periodo-first.semestre_ingresso
    tempos=first.atraso_semestres.value_counts().sort_index().rename_axis('semestres_apos_ingresso').reset_index(name='n')
    rows=[]
    for c in list(PERFIS)[-4:]:
        rows.append(dict(variavel=PERFIS[c],respostas_brutas=len(raw),vinculos_com_questionario=raw.id_discente.nunique(),
                         sim_primeira_resposta=int(first[c].eq(1).sum()),
                         chaves_periodo_conflitantes=int(raw.groupby(['id_discente','ano','periodo'])[c].nunique().gt(1).sum()),
                         vinculos_com_algum_sim=int(raw.groupby('id_discente')[c].max().eq(1).sum())))
    csv(pd.DataFrame(arquivos),'08_auxilios_por_arquivo')
    return csv(pd.DataFrame(rows),'06_auditoria_auxilios'),csv(tempos,'06b_momento_questionario_ufrn')


def preparar_unifesp(b):
    u=b[b.instituicao.eq('UNIFESP')].copy()
    trabalho=socio.limpar(u.trabalha).map(eda.normalizar)
    def trabalho_binario(v):
        if v.startswith(('SIM,','EMPREGADO(A)','MILITAR','FUNCIONARIO(A) PUBLICO','EXERCO ATIVIDADE')):
            return 1.
        if v.startswith(('NAO TRABALHO','DESEMPREGADO(A)','NUNCA TRABALHOU')):
            return 0.
        return np.nan
    u['trabalha_bin']=trabalho.map(trabalho_binario)
    u['nao_remunerado']=trabalho.str.contains('SIM, TENHO UM TRABALHO NAO REMUNERADO')
    renda=socio.limpar(u.faixa_renda_familiar).map(eda.normalizar)
    baixas=['NENHUMA RENDA','ATE MEIO SALARIO MINIMO','MAIS DE ½ A 1 SALARIO MINIMO E ½',
            'MAIS DE 1 E ½ A 2 SALARIOS MINIMOS','MAIS DE 2 A 3 SALARIOS MINIMOS']
    # NFKD transforma o caractere de fracao; normalizar ambos os lados.
    mapa={eda.normalizar(v):1. for v in baixas}
    for x in range(3,10): mapa[eda.normalizar(f'Mais de {x} a {x+1} salários mínimos')]=0.
    mapa[eda.normalizar('Acima de 10 salários mínimos')]=0.
    u['renda_baixa']=renda.map(mapa)
    assert not (socio.limpar(u.faixa_renda_familiar).notna() & u.renda_baixa.isna()).any(), 'Faixa de renda não mapeada'
    parents=[]
    for c in ['escolaridade_pai','escolaridade_mae']:
        s=socio.limpar(u[c]).map(socio.escolaridade)
        parents.append(s.map(lambda x: np.nan if pd.isna(x) or x=='Sem figura parental declarada' else float(x=='Superior completo ou pós')))
    p,m=parents
    u['superior_familiar']=np.where(p.eq(1)|m.eq(1),1.,np.where(p.eq(0)&m.eq(0),0.,np.nan))
    u['homem']=u.sexo_eda.map({'Masculino':1.,'Feminino':0.})
    u['idade5']=(u.idade_ingresso.astype(float)-20)/5
    u['noturno']=u.turno.map({'noturno':1.,'integral':0.})
    u['evasao_terminal']=u.status_padronizado.map({'evasao':1.,'conclusao':0.})
    u['questionario']=u.linkage_socioeconomico.eq('sim').astype(int)
    u['ano_ingresso']=u.ano_ingresso.astype(int)
    return u


def ajustar(d,formula,nome,interesse):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        fit=smf.glm(formula,d,family=sm.families.Binomial(),missing='raise').fit(maxiter=200)
    if not fit.converged or not np.isfinite(fit.params).all(): raise ValueError(f'Modelo não convergiu: {nome}')
    if np.linalg.matrix_rank(fit.model.exog)!=fit.model.exog.shape[1]: raise ValueError('Matriz sem posto completo')
    if any('separation' in str(x.message).lower() for x in w) or (fit.bse > 10).any():
        raise ValueError(f'Separação ou coeficiente instável: {nome}')
    cis=fit.conf_int(); rows=[]
    for term in fit.params.index:
        rows.append(dict(modelo=nome,termo=term,beta=fit.params[term],OR=np.exp(fit.params[term]),
                         IC95_inf=np.exp(cis.loc[term,0]),IC95_sup=np.exp(cis.loc[term,1]),
                         p=fit.pvalues[term],n=int(fit.nobs),convergiu=bool(fit.converged)))
    result=pd.DataFrame(rows); result['p_holm']=np.nan
    idx=result.index[result.termo.isin(interesse)]
    result.loc[idx,'p_holm']=multipletests(result.loc[idx,'p'],method='holm')[1]
    diag=dict(modelo=nome,n=int(fit.nobs),parametros=len(fit.params),eventos=int(fit.model.endog.sum()),
              nao_eventos=int((1-fit.model.endog).sum()),convergiu=True,
              prob_min=float(fit.fittedvalues.min()),prob_max=float(fit.fittedvalues.max()),
              numero_condicao=float(np.linalg.cond(fit.model.exog)),avisos='; '.join(str(x.message) for x in w))
    return result,diag


def modelos(u):
    vars=[*EXPOSICOES,'homem','idade5','noturno']
    for v in vars: u[v]=pd.to_numeric(u[v],errors='coerce').astype(float)
    formula='evasao_terminal ~ trabalha_bin + renda_baixa + superior_familiar + homem + idade5 + noturno + C(ano_ingresso)'
    rows=[]; flow=[]; diag=[]; principal=None
    for nome,filtro in [('principal_2016_2021',u.ano_ingresso.between(2016,2021)),
                        ('sensibilidade_2016_2019',u.ano_ingresso.between(2016,2019)),
                        ('sensibilidade_2016_2024',u.ano_ingresso.between(2016,2024)),
                        ('sem_trabalho_nao_remunerado',u.ano_ingresso.between(2016,2021)&~u.nao_remunerado)]:
        d=u[filtro].copy(); terminal=d[d.evasao_terminal.notna()]; linked=terminal[terminal.questionario.eq(1)]
        completos=linked.dropna(subset=vars).copy()
        flow.append(dict(modelo=nome,n_no_recorte=len(d),conclusao=int(d.status_padronizado.eq('conclusao').sum()),
                         evasao=int(d.status_padronizado.eq('evasao').sum()),censura=int(d.status_padronizado.eq('censura').sum()),
                         ambigua=int(d.status_padronizado.eq('ambigua').sum()),terminais=len(terminal),
                         terminais_vinculados=len(linked),casos_completos=len(completos)))
        sem_contraste=completos.groupby('ano_ingresso').evasao_terminal.nunique().loc[lambda s:s<2]
        if len(sem_contraste):
            diag.append(dict(modelo=nome,n=len(completos),convergiu=False,
                             avisos='Não ajustado: separação por coorte sem os dois desfechos: '+', '.join(map(str,sem_contraste.index))))
            continue
        res,dia=ajustar(completos,formula,nome,list(EXPOSICOES)); rows.append(res); diag.append(dia)
        if nome.startswith('principal'): principal=completos
    categorica=principal.copy()
    categorica['idade_grupo']=categorica.idade_faixa.astype(str)
    res,dia=ajustar(categorica,formula.replace('idade5','C(idade_grupo)'),
                   'sensibilidade_idade_categorica',list(EXPOSICOES))
    rows.append(res); diag.append(dia)
    d=u[u.ano_ingresso.between(2016,2021)&u.status_padronizado.isin(['evasao','conclusao','censura'])].copy()
    d['evasao_status']=d.status_padronizado.eq('evasao').astype(int)
    d['ativo_status']=d.status_padronizado.eq('censura').astype(int)
    link,linkdiag=ajustar(d,'questionario ~ evasao_status + ativo_status + C(ano_ingresso)',
                          'vinculacao_2016_2021',['evasao_status','ativo_status'])
    diag.append(linkdiag)
    return (csv(pd.concat(rows,ignore_index=True),'10_modelos_unifesp'),csv(pd.DataFrame(flow),'09_fluxo_modelos'),
            csv(pd.DataFrame(diag),'11_diagnosticos'),csv(link,'12_modelo_vinculacao'),principal)


def proporcoes_modelo(d):
    rows=[]
    for c,label in EXPOSICOES.items():
        for valor,g in d.groupby(c):
            n=len(g); e=int(g.evasao_terminal.sum()); lo,hi=proportion_confint(e,n,method='wilson')
            rows.append(dict(variavel=label,grupo=int(valor),evasoes=e,terminais=n,percentual=100*e/n,
                             IC95_inf=100*lo,IC95_sup=100*hi))
    return csv(pd.DataFrame(rows),'13_proporcoes_amostra_modelo')


def grafico_ies(props):
    d=props[props.cenario.eq('2014_2024')].pivot(index='instituicao',columns='status',values='percentual_peso_igual_coortes')
    fig,ax=plt.subplots(figsize=(9,4)); d.reindex(index=eda.IES,columns=STATUS).plot.barh(stacked=True,color=eda.CORES_STATUS,ax=ax)
    ax.set_xlabel('% com pesos iguais para as coortes'); ax.set_ylabel('')
    ax.set_title('Situação observada por instituição | coortes 2014–2024\nPadronização de composição, não de tempo de acompanhamento',fontsize=11)
    ax.legend(eda.ROTULOS_STATUS,loc='upper center',bbox_to_anchor=(.5,-.2),ncol=4)
    return figsave(fig,'01_status_padronizacao_coortes')


def forest(modelos):
    d=modelos[modelos.modelo.eq('principal_2016_2021') & modelos.termo.isin(EXPOSICOES)].copy()
    fig,ax=plt.subplots(figsize=(10,3.8)); y=np.arange(len(d))
    ax.errorbar(d.OR,y,xerr=[d.OR-d.IC95_inf,d.IC95_sup-d.OR],fmt='o',color='#327c69',capsize=5)
    ax.set_yticks(y,[EXPOSICOES[x] for x in d.termo]); ax.axvline(1,color='grey',linestyle='--')
    ax.set_xscale('log'); ax.set_xlabel('Razão de chances ajustada e IC95% (escala log)')
    ax.set_title('UNIFESP: evasão versus conclusão entre saídas observadas\nCasos completos, ingresso 2016–2021',fontsize=11)
    return figsave(fig,'02_OR_unifesp')


def grafico_perfil(freq,variaveis,nome):
    selecao=freq[freq.coorte.eq('Todas') & freq.variavel.isin(variaveis)
                 & freq.categoria.ne('Sem informação') & freq.status.eq('evasao')].copy()
    grupos=list(selecao.groupby(['instituicao','variavel'],sort=False))
    fig,axes=plt.subplots(len(grupos),1,figsize=(10,max(3,1.9*len(grupos))),squeeze=False)
    for ax,((ies,var),d) in zip(axes.flat,grupos):
        if var=='Idade no ingresso':
            d=d.assign(ordem=d.categoria.map({'Até 19':0,'20–24':1,'25–29':2,'30 ou mais':3})).sort_values('ordem',ascending=False)
        y=np.arange(len(d))
        ax.errorbar(d.percentual,y,xerr=[d.percentual-d.ic95_inf,d.ic95_sup-d.percentual],fmt='o',capsize=3)
        ax.set_yticks(y,[f'{r.categoria} (n={r.denominador})' for r in d.itertuples()])
        ax.set_xlim(0,100); ax.set_title(f'{ies} | {var}',fontsize=10); ax.grid(axis='x',alpha=.2)
    axes[-1,0].set_xlabel('Evasão observada (%) e IC95% | sem ajuste por coorte ou acompanhamento')
    return figsave(fig,nome)


def manifesto(nome,b,hash_inicio):
    assert hashlib.sha256(eda.FONTE.read_bytes()).hexdigest()==hash_inicio
    assert not b.duplicated(['instituicao','id_aluno']).any()
    import scipy,statsmodels
    out=dict(notebook=nome,fonte=str(eda.FONTE),sha256=hash_inicio,n=len(b),seed=SEED,
             simulacoes=B,scipy=scipy.__version__,statsmodels=statsmodels.__version__,pandas=pd.__version__)
    (OUT/f'manifesto_{nome}.json').write_text(json.dumps(out,indent=2),encoding='utf-8')
