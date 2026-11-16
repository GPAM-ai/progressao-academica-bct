"""Preparacao auditavel para os notebooks exploratorios de BCT."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

PIPELINE = Path(__file__).resolve().parents[1]
FONTE = PIPELINE / "dados_processados/base_final/base_comparativa_v2_2014_2024.csv"
SAIDA = PIPELINE / "outputs/exploratoria_notebooks_2014_2024"
RECORTES = PIPELINE / "dados_processados/subconjuntos_eda"
IES = ["UNIFESP", "UFRN", "UNIFAL"]
STATUS = ["evasao", "conclusao", "censura", "ambigua"]
ROTULOS_STATUS = ["Evasão", "Conclusão", "Censura", "Ambígua"]
CORES_STATUS = ["#c55350", "#348365", "#4c7caa", "#a09c9a"]
CORES_IES = {"UNIFESP": "#348365", "UFRN": "#4c7caa", "UNIFAL": "#b26380"}
ANO_MADURA = 2021


def normalizar(valor):
    if pd.isna(valor):
        return ""
    texto = unicodedata.normalize("NFKD", str(valor))
    texto = "".join(c for c in texto if not unicodedata.combining(c))
    return " ".join(texto.strip().upper().split())


def informado(serie):
    s = serie.map(normalizar).str.replace(r"^[A-Z0-9]+\)\s*", "", regex=True)
    ausentes = {"", "NAN", "NONE", "<NA>", "NAO INFORMADO", "NAO INFORMADA",
                "NAO DECLARADO", "NAO DECLARADA", "SEM DECLARACAO", "NAO SEI"}
    return ~s.isin(ausentes) & ~s.str.startswith(("NAO_DISPONIVEL", "NAO DISPONIVEL"))


def escola(valor):
    s = normalizar(valor)
    if not s or s in {"NAO INFORMADO", "NAO INFORMADA"}:
        return pd.NA
    if "MAIOR PARTE" in s or "PARTE EM" in s:
        return "Trajetória mista/parcial"
    if "PUBLICA" in s:
        return "Integralmente pública"
    if "PARTICULAR" in s:
        return "Integralmente particular (com/sem bolsa)"
    return "Outra categoria"


def modalidade_cota(valor):
    s = normalizar(valor)
    if not s or s in {"NAO INFORMADO", "NAO INFORMADA"}:
        return "Sem descrição"
    if "AMPLA CONCORRENCIA" in s or s == "AC" or s.startswith("AC -"):
        if "DEFICIENCIA" in s or "PCD" in s or "PCD" in s.replace("-", ""):
            return "Reserva PcD vinculada à AC"
        return "Ampla concorrência"
    if "MICRORREGIO" in s:
        return "Modalidade territorial"
    if re.fullmatch(r"L\d+|T\d+|L[BI]_[A-Z_]+", s):
        return "Código de reserva sem descrição"
    if any(x in s for x in ("ESCOLA", "COTISTA", "DEFICIENCIA", "INDIGEN")):
        return "Reserva de vagas descrita"
    return "Descrição a revisar"


def carregar_base():
    b = pd.read_csv(FONTE, encoding="utf-8-sig", dtype="string")
    assert b.versao_base.eq('comparativa_v2_20261001').all(), 'Versao de referencia inesperada.'
    originais = list(b.columns)
    obrigatorias = {"id_aluno", "instituicao", "ano_ingresso", "situacao_original",
                    "status_padronizado", "tipo_cota", "precisao_data_evento"}
    assert obrigatorias.issubset(b.columns), "Faltam colunas obrigatorias na base-mae."
    assert set(b.instituicao.dropna()) == set(IES)
    assert not b[["instituicao", "id_aluno"]].isna().any().any()
    assert not b.duplicated(["instituicao", "id_aluno"]).any(), "IDs duplicados: auditar antes de agregar."
    assert b.status_padronizado.isin(STATUS).all()
    assert not b.curso_original.str.contains("DO MAR", case=False, na=False).any()
    assert not b.situacao_original.map(normalizar).str.contains("DESISTENTE VESTIBULAR").any()
    for col in ["ano_ingresso", "semestre_ingresso", "ano_evento", "semestre_evento",
                "tempo_semestres", "idade_ingresso", "ano_nascimento", "renda_original",
                "renda_per_capita", "evento_evasao", "evento_conclusao", "censura"]:
        b[col] = pd.to_numeric(b[col], errors="coerce")
    assert b.ano_ingresso.between(2014, 2024).all()
    assert b.semestre_ingresso.isin([1, 2]).all()
    for col, st in [("evento_evasao", "evasao"), ("evento_conclusao", "conclusao"), ("censura", "censura")]:
        assert b[col].eq(b.status_padronizado.eq(st).astype(int)).all(), f"Indicador divergente: {col}"

    b["sexo_eda"] = b.sexo.map(normalizar).map({"F": "Feminino", "FEMININO": "Feminino",
                                                "M": "Masculino", "MASCULINO": "Masculino"})
    mapa_raca = {"BRANCO": "Branca", "BRANCA": "Branca", "PARDO": "Parda", "PARDA": "Parda",
                 "PRETA": "Preta", "PRETO": "Preta", "NEGRO": "Negra (categoria original)",
                 "AMARELA": "Amarela", "AMARELO (DE ORIGEM ORIENTAL)": "Amarela",
                 "INDIGENA": "Indígena", "CIGANO": "Cigana (categoria original)",
                 "REMANESCENTE DE QUILOMBO": "Remanescente de quilombo"}
    b["raca_cor_eda"] = b.raca_cor.map(normalizar).map(mapa_raca)
    b["escola_eda"] = b.tipo_escola_em.map(escola)
    b["cotista_indicador_eda"] = b.cotista.map(normalizar).map(
        {"SIM": True, "T": True, "TRUE": True, "NAO": False, "F": False, "FALSE": False}).astype("boolean")
    b["modalidade_cota_eda"] = b.tipo_cota.map(modalidade_cota)
    reserva = b.modalidade_cota_eda.isin(["Reserva de vagas descrita", "Código de reserva sem descrição"])
    b["conflito_cota_eda"] = (
        (b.modalidade_cota_eda.eq("Ampla concorrência") & b.cotista_indicador_eda.eq(True))
        | (reserva & b.cotista_indicador_eda.eq(False))).fillna(False)
    b["grupo_cota_eda"] = b.modalidade_cota_eda.mask(b.conflito_cota_eda, "Divergência a revisar")
    b["coorte_2014_2021"] = b.ano_ingresso.le(ANO_MADURA)
    b["semestre_ingresso_assumido"] = b.observacao.str.contains("semestre_ingresso_assumido", na=False)
    tempo = 2 * (b.ano_evento - b.ano_ingresso) + b.semestre_evento - b.semestre_ingresso + 1
    b["tempo_recalculado_eda"] = tempo
    b["tempo_coerente_eda"] = (b.semestre_evento.isin([1, 2]) & tempo.ge(1)
                                & tempo.eq(b.tempo_semestres)).fillna(False)
    b["evento_terminal_eda"] = b.status_padronizado.isin(["evasao", "conclusao"])
    b["evento_tempo_descritivo_eda"] = (
        b.evento_terminal_eda & b.tempo_coerente_eda
        & b.precisao_data_evento.isin(["data_informada", "aproximada_por_snapshot"]))
    b.attrs["colunas_originais"] = originais
    return b


def salvar_tabela(df, nome):
    pasta = SAIDA / "tabelas"
    pasta.mkdir(parents=True, exist_ok=True)
    df.to_csv(pasta / f"{nome}.csv", index=False, encoding="utf-8-sig")
    return df


def frequencias(b, grupos, categoria):
    dados = b.copy()
    dados[categoria] = dados[categoria].fillna("Não informado")
    out = dados.groupby(grupos + [categoria], dropna=False, observed=True).size().rename("n").reset_index()
    out["denominador"] = out.groupby(grupos, dropna=False)["n"].transform("sum")
    out["percentual"] = 100 * out.n / out.denominador
    return out


def tabelas_qualidade(b):
    registros = []
    for inst, g in b.groupby("instituicao"):
        registros.append(dict(instituicao=inst, vinculos=len(g), ids_distintos=g.id_aluno.nunique(),
            duplicados=g.duplicated("id_aluno").sum(), coorte_min=int(g.ano_ingresso.min()),
            coorte_max=int(g.ano_ingresso.max()), eventos_ano_min=g.ano_evento.min(),
            eventos_ano_max=g.ano_evento.max(), status_ambiguos=g.status_padronizado.eq("ambigua").sum(),
            sexo_invalido=(informado(g.sexo) & g.sexo_eda.isna()).sum(),
            conflitos_cota=g.conflito_cota_eda.sum(),
            tempo_nao_positivo=g.tempo_semestres.le(0).sum(),
            tempo_incoerente=(g.tempo_semestres.notna() & ~g.tempo_coerente_eda).sum(),
            ingresso_semestre_assumido=g.semestre_ingresso_assumido.sum(),
            eventos_apos_2025=(g.evento_terminal_eda & g.ano_evento.gt(2025)).sum()))
    qualidade = salvar_tabela(pd.DataFrame(registros), "01_qualidade_por_instituicao")

    cobertura = []
    validas = {"sexo": "sexo_eda", "raca_cor": "raca_cor_eda", "tipo_escola_em": "escola_eda"}
    for inst, g in b.groupby("instituicao"):
        for col in b.attrs["colunas_originais"]:
            presentes = informado(g[col])
            util = g[validas[col]].notna() if col in validas else presentes
            nota = "Preenchimento não comprova comparabilidade ou validade."
            if col == "tipo_cota":
                nota = "Descrição presente pode divergir do indicador ou conter só código; ver auditoria de cotas."
            if col in {"renda_original", "renda_per_capita"}:
                nota = "Somente preenchimento numérico; definição e valores precisam de auditoria. Não usado em médias."
            if col == "ano_evento":
                nota = "Inclui eventos e censuras herdadas. Data aproximada/ausente discriminada em outra tabela."
            cobertura.append(dict(instituicao=inst, variavel=col, n_total=len(g), n_preenchido=g[col].notna().sum(),
                n_informativo=util.sum(), n_ausente_ou_nao_informativo=len(g)-util.sum(),
                percentual_informativo=100*util.mean(), criterio=nota))
    salvar_tabela(pd.DataFrame(cobertura), "02_cobertura_colunas")
    mapa = b.groupby(["instituicao", "cotista", "tipo_cota", "modalidade_cota_eda", "grupo_cota_eda",
                       "conflito_cota_eda"], dropna=False).size().rename("n").reset_index()
    salvar_tabela(mapa, "03_auditoria_cotas")
    salvar_tabela(b.groupby(["instituicao", "sexo", "sexo_eda"], dropna=False).size().rename("n").reset_index(),
                 "04_auditoria_sexo")
    mapa_raca = b.groupby(["instituicao", "raca_cor", "raca_cor_eda"], dropna=False).size().rename("n").reset_index()
    salvar_tabela(mapa_raca, "05_auditoria_raca")
    renda = []
    for inst, g in b.groupby("instituicao"):
        for col in ["renda_original", "renda_per_capita"]:
            s = g[col].dropna()
            renda.append(dict(instituicao=inst, campo=col, n_numerico=len(s), n_negativo=s.lt(0).sum(),
                n_acima_100000=s.gt(100000).sum(), maximo=s.max(),
                criterio="100000 é apenas sinalizador de inspeção; nenhuma correção/imputação foi aplicada."))
    salvar_tabela(pd.DataFrame(renda), "06_auditoria_rendas")
    esquema = pd.DataFrame({"coluna": b.attrs["colunas_originais"],
                            "tipo_leitura": [str(b[c].dtype) for c in b.attrs["colunas_originais"]]})
    salvar_tabela(esquema, "00_colunas_base_mae")
    return qualidade, pd.DataFrame(cobertura)


def exportar_recortes(b):
    RECORTES.mkdir(parents=True, exist_ok=True)
    conjuntos = [
        ("base_coortes_2014_2021", b.coorte_2014_2021,
         "Situação observada em coortes mais antigas; acompanhamento não necessariamente igual."),
        ("base_perfil_demografico_unifesp_ufrn", b.instituicao.isin(["UNIFESP", "UFRN"])
         & b.sexo_eda.notna() & b.raca_cor_eda.notna(),
         "Perfis com sexo e raça/cor informativos; categoria Negra da UFRN preservada."),
    ]
    for inst in ["UNIFESP", "UFRN"]:
        socio = b.instituicao.eq(inst) & b.linkage_socioeconomico.eq("sim")
        variaveis = ["tipo_escola_em", "faixa_renda_familiar", "escolaridade_pai", "escolaridade_mae", "trabalha"]
        if inst == "UFRN":
            variaveis = ["tipo_escola_em", "renda_original", "auxilio_alimentacao", "auxilio_moradia"]
        socio &= pd.concat([informado(b[c]) for c in variaveis], axis=1).any(axis=1)
        conjuntos.append((f"base_socioeconomica_{inst.lower()}", socio,
                          "Questionário vinculado e algum campo informativo; não equivale a questionário completo ou perfil de ingresso."))
        conjuntos.append((f"base_concluintes_socio_{inst.lower()}", socio & b.status_padronizado.eq("conclusao"),
                          "Perfil disponível de concluintes; denominador não é o conjunto de ingressantes."))
    for inst in IES:
        conjuntos.append((f"base_tempos_eventos_{inst.lower()}", b.instituicao.eq(inst) & b.evento_tempo_descritivo_eda,
                          "Somente eventos datados coerentes; sem censurados. Recorte descritivo, não base pronta para sobrevivência."))
    catalogo = []
    for nome, mask, finalidade in conjuntos:
        recorte = b.loc[mask].copy()
        caminho = RECORTES / f"{nome}.csv"
        recorte.to_csv(caminho, index=False, encoding="utf-8-sig")
        relido = pd.read_csv(caminho, encoding="utf-8-sig", usecols=["id_aluno"])
        assert len(relido) == len(recorte)
        catalogo.append(dict(arquivo=nome+".csv", n=len(recorte),
            unifesp=int(recorte.instituicao.eq("UNIFESP").sum()), ufrn=int(recorte.instituicao.eq("UFRN").sum()),
            unifal=int(recorte.instituicao.eq("UNIFAL").sum()), finalidade=finalidade, caminho=str(caminho)))
    return salvar_tabela(pd.DataFrame(catalogo), "07_catalogo_subconjuntos")


def tabela_tempos(b):
    rows = []
    for inst in IES:
        for status in ["evasao", "conclusao"]:
            g = b.loc[b.instituicao.eq(inst) & b.status_padronizado.eq(status)]
            validos = g.loc[g.evento_tempo_descritivo_eda]
            t = validos.tempo_recalculado_eda
            rows.append(dict(instituicao=inst, status=status, n_total=len(g), n_com_tempo_coerente=len(t),
                percentual_com_tempo=100*len(t)/len(g) if len(g) else np.nan,
                n_sem_data=(g.ano_evento.isna() | g.semestre_evento.isna()).sum(),
                n_com_data_invalida=(g.ano_evento.notna() & g.semestre_evento.notna() & ~g.tempo_coerente_eda).sum(),
                n_ingresso_semestre_assumido=validos.semestre_ingresso_assumido.sum(),
                n_snapshot=validos.precisao_data_evento.eq("aproximada_por_snapshot").sum(),
                q1=t.quantile(.25), mediana=t.median(), q3=t.quantile(.75),
                observacao="Semestre inclusivo (+1); condicionado a evento e data disponível; não estima sobrevivência."))
    return salvar_tabela(pd.DataFrame(rows), "15_tempos_eventos_e_cobertura")


def configurar_figuras():
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 12,
                         "axes.labelsize": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "figure.dpi": 110, "savefig.dpi": 180, "axes.axisbelow": True})


def salvar_figura(fig, nome, titulo, nota="", margem_inferior=None):
    pasta = SAIDA / "figuras"
    pasta.mkdir(parents=True, exist_ok=True)
    fig.suptitle(titulo, fontsize=14, fontweight="bold", y=.99)
    if nota:
        fig.text(.5, .015, nota, ha="center", va="bottom", fontsize=9)
    margem = margem_inferior if margem_inferior is not None else (.09 if nota else .025)
    fig.tight_layout(rect=(0, margem, 1, .945))
    for ext in ["png", "pdf"]:
        fig.savefig(pasta / f"{nome}.{ext}", facecolor="white")


def salvar_manifesto(b, notebook):
    import matplotlib
    SAIDA.mkdir(parents=True, exist_ok=True)
    manifest = {"fonte": str(FONTE), "sha256_fonte": hashlib.sha256(FONTE.read_bytes()).hexdigest(),
                "registros": len(b), "colunas_originais": len(b.attrs["colunas_originais"]),
                "coortes": [2014, 2024], "corte_coortes_antigas": ANO_MADURA,
                "notebook": notebook, "pandas": pd.__version__, "numpy": np.__version__,
                "matplotlib": matplotlib.__version__, "regra_temporal": "2*(ano_evento-ano_ingresso)+sem_evento-sem_ingresso+1",
                "limitacao_temporal": "Situações da base-mãe têm observações heterogêneas; nenhum corte final comum foi imposto."}
    (SAIDA / f"manifesto_{notebook}.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest
