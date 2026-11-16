"""Auditoria e analise agregada do perfil socioeconomico da UNIFESP."""
from pathlib import Path
import hashlib
import re
import textwrap

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import chi2_contingency

import bct_eda as eda

OUT = eda.PIPELINE / 'outputs/perfil_socioeconomico_unifesp'
RAW_DEFAULT = eda.PIPELINE / 'dados_brutos/UNIFESP/socioeconomicos_2016_2024'
QUESTOES = {
    'quest19': 'Escolaridade do pai', 'quest20': 'Escolaridade da mãe',
    'quest23': 'Renda familiar (faixas)', 'quest27': 'Situação de trabalho',
    'quest25': 'Responsável financeiro', 'quest13': 'Escola no ensino médio',
    'quest32': 'Programa de transferência de renda', 'quest8': 'Raça/cor',
    'quest5': 'Filhos', 'quest43': 'Deslocamento previsto',
    'quest61': 'Jornada de trabalho', 'quest24': 'Pessoas na renda familiar',
    'quest16': 'Iniciou outra graduação', 'quest38': 'Moradia prevista',
}
INTEGRADAS = {
    'escolaridade_pai': 'Escolaridade do pai', 'escolaridade_mae': 'Escolaridade da mãe',
    'faixa_renda_familiar': 'Renda familiar', 'trabalha': 'Trabalho',
    'tipo_escola_em': 'Escola no ensino médio', 'raca_cor_eda': 'Raça/cor',
    'sexo_eda': 'Sexo', 'idade_ingresso': 'Idade no ingresso',
}
STATUS = eda.STATUS
ROTULOS = dict(zip(STATUS, eda.ROTULOS_STATUS))


def limpar(s):
    t = s.astype('string').str.strip().str.replace(r'^[A-Za-z0-9]+\)\s*', '', regex=True)
    norm = t.map(eda.normalizar)
    return t.mask(~eda.informado(t) | norm.str.contains('NAO SEI|NAO SE APLICA', regex=True))


def tabela(d, nome):
    (OUT / 'tabelas').mkdir(parents=True, exist_ok=True)
    d.to_csv(OUT / 'tabelas' / f'{nome}.csv', index=False, encoding='utf-8-sig')
    return d


def figura(fig, nome):
    (OUT / 'figuras').mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    for ext in ['png', 'pdf']:
        fig.savefig(OUT / 'figuras' / f'{nome}.{ext}', dpi=150, bbox_inches='tight')
    return fig


def carregar_brutos(pasta=RAW_DEFAULT):
    partes, auditoria, hashes = [], [], []
    caminhos = sorted(pasta.glob('dados_socioeconomicos_*.csv'))
    if len(caminhos) != 9:
        raise ValueError('Esperados os nove CSVs de 2016 a 2024. Confira PASTA_QUESTIONARIOS.')
    for p in caminhos:
        d = pd.read_csv(p, dtype='string', encoding='utf-8-sig')
        d.columns = d.columns.str.lower().str.strip()
        cursos = ['INTERDISCIPLINAR EM CIENCIA E TECNOLOGIA - INTEGRAL',
                  'INTERDISCIPLINAR EM CIENCIA E TECNOLOGIA - NOTURNO']
        d = d[d.descr_curso.map(eda.normalizar).isin(cursos)
              & d.campus.map(eda.normalizar).eq('SAO JOSE DOS CAMPOS')].copy()
        d['ano_referencia'] = pd.to_numeric(d.ano, errors='raise').astype(int)
        assert d.ano_referencia.between(2016, 2024).all()
        for c in QUESTOES:
            if c not in d:
                d[c] = pd.NA
        d['arquivo'] = p.name
        hashes.append({'arquivo': p.name, 'sha256': hashlib.sha256(p.read_bytes()).hexdigest()})
        partes.append(d)
    bruto = pd.concat(partes, ignore_index=True)
    keys = ['cpfdescaracterizado', 'descr_curso', 'ano_referencia']
    missing = bruto[keys].isna().any(axis=1) | bruto.cpfdescaracterizado.fillna('').str.strip().eq('')
    dup = bruto.duplicated(keys, keep=False) & ~missing
    # Chave mascarada repetida nao e prova de mesma pessoa: retirar todo o grupo.
    bruto['chave_ambigua'] = dup | missing
    for (arq, ano), g in bruto.groupby(['arquivo', 'ano_referencia']):
        auditoria.append(dict(arquivo=arq, ano_referencia=ano, registros=len(g),
                             excluidos_chave_ambigua=int(g.chave_ambigua.sum()),
                             registros_analise=int((~g.chave_ambigua).sum())))
    analise = bruto[~bruto.chave_ambigua].copy()
    for c in QUESTOES:
        analise[c + '_limpo'] = limpar(analise[c])
    # Nenhum identificador pessoal precisa aparecer nas tabelas/figuras do notebook.
    analise = analise.drop(columns=['cpfdescaracterizado'])
    return bruto, analise, tabela(pd.DataFrame(auditoria), '01_fontes_e_chaves'), pd.DataFrame(hashes)


def cobertura_bruta(d):
    rows = []
    for ano,g in d.groupby('ano_referencia'):
        for c,label in QUESTOES.items():
            n = int(limpar(g[c]).notna().sum())
            rows.append(dict(ano_referencia=ano, variavel=label, campo=c, n=len(g),
                             informados=n, sem_resposta_definida=len(g)-n, percentual=100*n/len(g)))
    return tabela(pd.DataFrame(rows), '02_cobertura_questionarios')


def cobertura_integrada(u):
    rows=[]
    for grupos,g in u.groupby(['ano_ingresso','status_padronizado'], observed=True):
        n=int(g.linkage_socioeconomico.eq('sim').sum())
        rows.append(dict(ano_ingresso=grupos[0],status=grupos[1],n=len(g),vinculados=n,
                         sem_questionario=len(g)-n,percentual=100*n/len(g)))
    linkage=tabela(pd.DataFrame(rows),'03_vinculacao_coorte_status')
    rows=[]
    for recorte,g in [('2014-2024',u),('2016-2024',u[u.ano_ingresso.ge(2016)])]:
        for c,label in INTEGRADAS.items():
            n=int(limpar(g[c]).notna().sum())
            rows.append(dict(recorte=recorte,variavel=label,n=len(g),informados=n,percentual=100*n/len(g)))
    return linkage,tabela(pd.DataFrame(rows),'04_cobertura_integrada')


def frequencias_questionarios(d):
    rows=[]
    for c,label in QUESTOES.items():
        for ano,g in [('Todos',d),*list(d.groupby('ano_referencia'))]:
            s=limpar(g[c]).fillna('Sem resposta definida')
            for cat,n in s.value_counts().items():
                rows.append(dict(ano_referencia=str(ano),variavel=label,categoria=cat,
                                 n=int(n),denominador=len(g),percentual=100*n/len(g)))
    return tabela(pd.DataFrame(rows),'05_distribuicoes_questionarios')


def escolaridade(v):
    t=eda.normalizar(v)
    if not t: return pd.NA
    if 'NAO TIVE' in t: return 'Sem figura parental declarada'
    if 'ESPECIALIZACAO' in t or 'SUPERIOR - COMPLETO' in t: return 'Superior completo ou pós'
    if 'SUPERIOR - INCOMPLETO' in t: return 'Superior incompleto'
    if 'MEDIO' in t and 'INCOMPLETO' not in t: return 'Médio completo'
    if 'FUNDAMENTAL' in t or 'SEM INSTRUCAO' in t or ('MEDIO' in t and 'INCOMPLETO' in t):
        return 'Abaixo de médio completo'
    return pd.NA


def preparar_perfil(u):
    b=u.copy()
    for c in ['escolaridade_pai','escolaridade_mae']:
        b[c+'_grupo']=limpar(b[c]).map(escolaridade)
    b['trabalho_grupo']=limpar(b.trabalha)
    b['renda_grupo']=limpar(b.faixa_renda_familiar)
    b['idade_grupo']=pd.cut(b.idade_ingresso,[0,19,24,29,np.inf],labels=['Até 19','20 a 24','25 a 29','30 ou mais'])
    variaveis={'trabalho_grupo':'Trabalho','escolaridade_pai_grupo':'Escolaridade do pai',
               'escolaridade_mae_grupo':'Escolaridade da mãe','renda_grupo':'Renda familiar',
               'escola_eda':'Escola no ensino médio','raca_cor_eda':'Raça/cor',
               'sexo_eda':'Sexo','idade_grupo':'Faixa etária','turno':'Turno'}
    rows=[]
    # Percentuais de status observado, nao risco acumulado de evasao.
    for c,label in variaveis.items():
        for ano,g in [('Todas',b),*list(b.groupby('ano_ingresso'))]:
            cat=limpar(g[c]).fillna('Sem informação')
            tab=pd.crosstab(cat,g.status_padronizado).reindex(columns=STATUS,fill_value=0)
            for categoria,r in tab.iterrows():
                den=int(r.sum())
                for st,n in r.items():
                    rows.append(dict(coorte=str(ano),variavel=label,categoria=categoria,status=st,
                                     n=int(n),denominador=den,percentual=100*n/den))
    return b,variaveis,tabela(pd.DataFrame(rows),'06_perfil_status_coorte')


def associacoes(b,variaveis):
    rows=[]
    for ano,g in b.groupby('ano_ingresso'):
        for c,label in variaveis.items():
            s=limpar(g[c])
            tab=pd.crosstab(s,g.status_padronizado)
            n=tab.values.sum(); r,k=tab.shape
            v=np.nan; abaixo=np.nan
            if n>1 and min(r,k)>1:
                chi,_,_,expected=chi2_contingency(tab,correction=False)
                abaixo=float((expected<5).mean()*100)
                phi=max(0,chi/n-((k-1)*(r-1))/(n-1))
                den=min(r-1-(r-1)**2/(n-1),k-1-(k-1)**2/(n-1))
                if den>0: v=float(np.sqrt(phi/den))
            rows.append(dict(coorte=ano,variavel=label,n=int(n),categorias=r,status_distintos=k,
                             v_cramer_corrigido=v,celulas_esperadas_menor5_pct=abaixo,
                             alerta='Tabela esparsa' if abaixo>20 else ''))
    return tabela(pd.DataFrame(rows),'07_associacoes_por_coorte')


def heatmap(df,index,columns,value,title,nome,vmax=100):
    t=df.pivot(index=index,columns=columns,values=value)
    fig,ax=plt.subplots(figsize=(11,max(4,0.46*len(t))))
    im=ax.imshow(t.to_numpy(dtype=float),aspect='auto',vmin=0,vmax=vmax,cmap='YlGnBu')
    ax.set_yticks(range(len(t)),[textwrap.fill(str(x),28) for x in t.index])
    ax.set_xticks(range(len(t.columns)),[str(x) for x in t.columns])
    for i in range(len(t)):
        for j in range(len(t.columns)):
            v=t.iloc[i,j]
            ax.text(j,i,'–' if pd.isna(v) else (f'{v:.0f}' if vmax==100 else f'{v:.2f}'),
                    ha='center',va='center',fontsize=8,color='white' if pd.notna(v) and v>vmax*.65 else 'black')
    ax.set_title(title,pad=14)
    fig.colorbar(im,ax=ax,fraction=.025)
    return figura(fig,nome)


def barras_perfil(f,variaveis,nome):
    alturas=[max(3.5,1.8+.46*len(f[f.variavel.eq(v)&f.ano_referencia.eq('Todos')])) for v in variaveis]
    fig,axes=plt.subplots(len(variaveis),1,figsize=(11,sum(alturas)),squeeze=False,
                          gridspec_kw={'height_ratios':alturas})
    for ax,var in zip(axes.flat,variaveis):
        d=f[f.variavel.eq(var)&f.ano_referencia.eq('Todos')].sort_values('percentual')
        y=np.arange(len(d))
        ax.barh(y,d.percentual,color='#348365')
        ax.set_yticks(y,[textwrap.fill(re.sub(r'\s*\([^)]*\)', '', str(c)),48) for c in d.categoria],fontsize=9)
        for i,(_,r) in enumerate(d.iterrows()):
            ax.text(r.percentual+.6,i,f'{r.percentual:.1f}% (n={r.n})',va='center',fontsize=9)
        ax.set_xlim(0,max(d.percentual)*1.35+5)
        ax.set_title(var); ax.set_xlabel('% dos questionários com chave não repetida')
    return figura(fig,nome)


def barras_status(t,variavel,nome):
    d=t[t.variavel.eq(variavel)&t.coorte.eq('Todas')]
    tab=d.pivot(index='categoria',columns='status',values='percentual').reindex(columns=STATUS)
    ns=d.groupby('categoria').denominador.first().reindex(tab.index)
    fig,ax=plt.subplots(figsize=(11,max(4,len(tab)*.48)))
    tab.plot.barh(stacked=True,color=eda.CORES_STATUS,ax=ax,width=.75)
    ax.set_yticklabels([textwrap.fill(str(c),43)+f' (n={int(n)})' for c,n in zip(tab.index,ns)],fontsize=9)
    ax.set_xlabel('% dentro de cada categoria'); ax.set_ylabel('')
    ax.set_title(f'{variavel} e situação observada | ingresso 2016–2024\nCoortes agrupadas; sem ajuste de seguimento',fontsize=11)
    ax.legend(eda.ROTULOS_STATUS,loc='upper center',bbox_to_anchor=(.5,-.18),ncol=4)
    return figura(fig,nome)
