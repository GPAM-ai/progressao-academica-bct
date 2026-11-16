"""Evidencias de origem coletiva, cobertura e ausencia de datas de saida."""
import json
import re
import pandas as pd
import bct_sobrevivencia as s

FONTES = s.ROOT/'fontes_documentais/sobrevivencia_09'
UC_INICIAIS = {'CALCULO EM UMA VARIAVEL', 'FUNDAMENTOS DE BIOLOGIA MODERNA',
               'LOGICA DE PROGRAMACAO', 'QUIMICA GERAL'}
ORIGENS = {
    2014:'2014-03-06', 2015:'2015-02-23', 2016:'2016-02-29',
    2017:'2017-02-22', 2018:'2018-02-26', 2019:'2019-02-20',
    2020:'2020-03-02', 2021:'2021-05-05', 2022:'2022-04-11',
    2023:'2023-03-20', 2024:'2024-03-04'}
COMPLEMENTOS = {
    2017:('Guia do ingressante ICT 2017, p. 6 e 8; cabecalho interno de p. 8 tem ano 2016, mas recepcao e texto se referem a 2017',
          'https://www.unifesp.br/campus/sjc/images/sjc/Guia_do_Ingressante_2017.pdf'),
    2021:('Calendario 2021 publicado para TEDE indica 05/05 para calouros dos cursos de regime semestral; corroborado nas quatro UCs BCT',
          'https://unifesp.br/reitoria/prograd/pro-reitoria-de-graduacao/informacoes-institucionais/todos-os-arquivos/category/11-calendario-academico?download=925%3Acalendario-academico-curso-tede-2021'),
    2022:('Comunicado do ICT: inicio para calouros em 11/04, acolhida remota; aulas presenciais em 12/04; veteranos em 06/04',
          'https://retornoseguro-sjc.unifesp.br/funcionamento'),
    2023:('Calendario semestral 2023 lista SJC: calouros em 20/03 e veteranos em 13/03',
          'https://unifesp.br/campus/gua/images/CALENDARIO_2023_-_CURSOS_SEMESTRAIS_15_02_23.pdf')}


def origens_documentadas():
    """Valida a referencia coletiva nas quatro UCs; nao infere matricula individual."""
    meta = json.loads((FONTES/'metadados_turmas.json').read_text(encoding='utf-8'))
    urls = {r['url'].split('/')[-1]:r['url'] for r in meta['resources']}
    evidencias, origens = [], []
    for year, date in ORIGENS.items():
        file = f'turmas_{year}.xls'
        d = pd.read_excel(FONTES/file, dtype=str)
        d = d[d.descricao_curso.map(s.comum.normalizar_texto).isin(s.COURSES)
              & d.semestre.eq('1') & d.ano_letivo.eq(str(year))].copy()
        d['uc'] = d.materia.map(s.comum.normalizar_texto)
        d = d[d.uc.isin(UC_INICIAIS)].copy()
        d['inicio'] = pd.to_datetime(d.data_inicio.map(s.data_estrita))
        chosen = d[d.inicio.eq(pd.Timestamp(date))]
        assert set(chosen.uc) == UC_INICIAIS, f'Origem {year} sem as quatro UCs corroborantes'
        for (uc, start), g in d.groupby(['uc','inicio'], dropna=False):
            evidencias.append(dict(ano_ingresso=year, uc=uc, data_inicio=start,
                                   n_linhas=len(g), referencia_escolhida=start==pd.Timestamp(date)))
        note, url = COMPLEMENTOS.get(year, (
            'Referencia coletiva inferida das datas concordantes das quatro UCs iniciais; nao e dia individual de matricula', ''))
        origens.append(dict(ano_ingresso=year, origem_referencia=date,
            natureza_origem='inicio_coletivo_documentado' if year in COMPLEMENTOS else 'referencia_inferida_turmas',
            n_uc_corrobora=chosen.uc.nunique(), n_linhas_corrobora=len(chosen),
            fonte_turmas=urls[file], fonte_complementar=url, observacao=note,
            data_consulta='2026-09-30'))
    s.salvar(pd.DataFrame(evidencias), '13_evidencias_inicio_turmas')
    return s.salvar(pd.DataFrame(origens), '14_origens_por_coorte')


def diagnosticar_fontes(raw, b, obs):
    ing = raw[raw.familia.eq('ingressantes') & raw.id_aluno.isin(b.id_aluno)]
    sit = raw[raw.familia.eq('situacao')]
    missing = b[b.motivo.eq('evento_sem_data')].merge(
        ing[['id_aluno','nome','chave_nome','prefixo']], on='id_aluno', validate='one_to_one')
    linked = set(obs.loc[obs.familia.eq('situacao') & obs.id_aluno.notna(), 'id_aluno'])
    missing['origem_ausencia'] = 'chave_sem_correspondencia_segura'
    missing.loc[~missing.nome.isin(sit.nome), 'origem_ausencia'] = 'nome_ausente_dos_arquivos_BCT_situacao'
    mismatch = missing.nome.isin(sit.nome) & ~missing.chave_nome.isin(sit.chave_nome)
    missing.loc[mismatch, 'origem_ausencia'] = 'nome_localizado_em_outro_vinculo'
    missing.loc[missing.id_aluno.isin(linked), 'origem_ausencia'] = 'situacao_vinculada_sem_data_do_evento_atual'
    candidates = missing[mismatch][['id_aluno','nome','ano_ingresso']].merge(
        sit[['nome','ano_ingresso']].drop_duplicates(), on='nome', suffixes=('_ing','_sit'))
    # Um mesmo nome em outra coorte nao fornece a data de saida deste vinculo.
    if len(candidates):
        assert not candidates.ano_ingresso_ing.eq(candidates.ano_ingresso_sit).any()
    s.salvar(missing.groupby(['status_temporal','origem_ausencia']).size().rename('n').reset_index(),
             '15_origem_datas_ausentes')
    rows = []
    for file, g in sit.groupby('arquivo'):
        m = re.search(r'(\d)_semestre_(\d{4})', file)
        semester, year = map(int, m.groups())
        dates = g.data_saida.dropna()
        rows.append(dict(arquivo=file, semestre_referencia=semester, ano_referencia=year,
            n_linhas_BCT=len(g), n_datas=len(dates), menor_saida=dates.min(), maior_saida=dates.max(),
            saidas_no_ano_ingresso=int(g.data_saida.dt.year.eq(g.ano_ingresso).sum()),
            saidas_ate_ano_referencia=int(dates.dt.year.le(year).sum())))
    s.salvar(pd.DataFrame(rows), '16_cobertura_saidas_por_arquivo')
    new = []
    for p in sorted(FONTES.glob('discentes-informacoes-complementares_*_2026.csv')):
        d = s.ler(p)
        d = d[s.coluna(d,['CURSO']).map(s.comum.normalizar_texto).isin(s.COURSES)
              & pd.to_numeric(d.ANOINGRESSO, errors='coerce').between(2014,2024)]
        for status, g in d.groupby('SITUACAOACADEMICA'):
            new.append(dict(arquivo=p.name, situacao=status, n_linhas=len(g),
                n_datas_saida=int(g.DATASAIDA.notna().sum()),
                extracao_min=g.DATAEXTRACAO.min(), extracao_max=g.DATAEXTRACAO.max(),
                uso='consulta_de_cobertura_nao_incorporada_ao_seguimento'))
    s.salvar(pd.DataFrame(new), '17_consulta_complementares_2026')


def cobertura_primeiro_ano(b, intervals):
    """Classifica conhecimento do desfecho em 365,25 dias; desconhecido nao e zero."""
    d = b.copy()
    d['resultado_primeiro_ano'] = 'indeterminado'
    early = d.elegivel & d.tempo_anos.le(1)
    d.loc[early & d.evento.eq(1), 'resultado_primeiro_ano'] = 'evasao_datada'
    d.loc[early & d.evento.eq(2), 'resultado_primeiro_ano'] = 'conclusao_datada'
    d.loc[d.elegivel & (d.tempo_anos.gt(1) | (d.evento.eq(0) & d.tempo_anos.ge(1))),
          'resultado_primeiro_ano'] = 'sem_saida_ate_um_ano_registro_coerente'
    for row in intervals.itertuples():
        index = d.id_aluno.eq(row.id_aluno)
        if row.tempo_fim_intervalo <= 1:
            d.loc[index, 'resultado_primeiro_ano'] = 'evasao_intervalo' if row.evento==1 else 'conclusao_intervalo'
        elif row.tempo_inicio_intervalo >= 1:
            d.loc[index, 'resultado_primeiro_ano'] = 'sem_saida_ate_um_ano_registro_coerente'
    d[['id_aluno','ano_ingresso','resultado_primeiro_ano']].to_csv(
        s.PRIVATE/'cobertura_primeiro_ano_restrita.csv', index=False, encoding='utf-8-sig')
    table = pd.crosstab(d.ano_ingresso, d.resultado_primeiro_ano).reindex(
        columns=['evasao_datada','conclusao_datada','evasao_intervalo','conclusao_intervalo',
                 'sem_saida_ate_um_ano_registro_coerente','indeterminado'], fill_value=0)
    table['n_total'] = table.sum(axis=1)
    table['pct_indeterminado'] = 100*table.indeterminado/table.n_total
    # Intervalo de identificacao puramente descritivo, nao um IC e nao KM.
    e = table.evasao_datada+table.evasao_intervalo
    table['frac_evasao_min_compativel'] = e/table.n_total
    table['frac_evasao_max_conservadora'] = (e+table.indeterminado)/table.n_total
    assert table.n_total.sum() == len(b)
    return s.salvar(table.reset_index(), '18_cobertura_primeiro_ano')
