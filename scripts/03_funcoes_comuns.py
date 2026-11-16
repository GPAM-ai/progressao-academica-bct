"""
Funcoes comuns para a base minima BCT.
"""

from __future__ import annotations

import hashlib
import io
import re
import unicodedata
from pathlib import Path
from typing import Iterable

import pandas as pd


RAIZ_DADOS = Path(__file__).resolve().parents[1] / 'dados_brutos'
PROJETO = RAIZ_DADOS / "tcc2_bct_pipeline"
BASES_HARMONIZADAS = PROJETO / "dados_processados" / "bases_harmonizadas"
BASE_FINAL = PROJETO / "dados_processados" / "base_final"
OUTPUT_TABELAS = PROJETO / "outputs" / "tabelas"
OUTPUT_GRAFICOS = PROJETO / "outputs" / "graficos"
OUTPUT_RELATORIOS = PROJETO / "outputs" / "relatorios"

COLUNAS_BASE_MINIMA = [
    "id_aluno",
    "instituicao",
    "curso_original",
    "curso_padronizado",
    "campus",
    "turno",
    "ano_ingresso",
    "semestre_ingresso",
    "situacao_original",
    "status_padronizado",
    "ano_evento",
    "semestre_evento",
    "tempo_semestres",
    "evento_evasao",
    "evento_conclusao",
    "censura",
    "fonte_arquivo",
    "observacao",
]


def garantir_pastas() -> None:
    for pasta in [BASES_HARMONIZADAS, BASE_FINAL, OUTPUT_TABELAS, OUTPUT_GRAFICOS, OUTPUT_RELATORIOS]:
        pasta.mkdir(parents=True, exist_ok=True)


def fix_mojibake(valor: object) -> str:
    if pd.isna(valor):
        return ""
    texto = str(valor)
    for _ in range(3):
        if "Ã" not in texto and "Â" not in texto and "�" not in texto:
            break
        try:
            novo = texto.encode("latin1", errors="strict").decode("utf-8", errors="strict")
        except UnicodeError:
            break
        if novo == texto:
            break
        texto = novo
    return texto


def normalizar_texto(valor: object) -> str:
    texto = fix_mojibake(valor).strip().upper()
    texto = unicodedata.normalize("NFKD", texto)
    texto = "".join(c for c in texto if not unicodedata.combining(c))
    texto = re.sub(r"\s+", " ", texto)
    return texto.strip()


def chave_hash(*partes: object, prefixo: str = "") -> str:
    bruto = "||".join(normalizar_texto(p) for p in partes)
    digest = hashlib.sha1(bruto.encode("utf-8")).hexdigest()[:16]
    return f"{prefixo}{digest}" if prefixo else digest


def ler_csv_robusto(caminho: Path, **kwargs) -> pd.DataFrame:
    tentativas = [
        {"encoding": "utf-8-sig"},
        {"encoding": "utf-8"},
        {"encoding": "latin1"},
        {"encoding": "cp1252"},
    ]
    ultimo_erro: Exception | None = None
    for params in tentativas:
        try:
            return pd.read_csv(caminho, **params, **kwargs)
        except Exception as erro:  # noqa: BLE001
            ultimo_erro = erro
    raise RuntimeError(f"Nao foi possivel ler {caminho}: {ultimo_erro}")


def ler_csv_unifal(caminho: Path) -> pd.DataFrame:
    texto = caminho.read_text(encoding="utf-8-sig", errors="replace")
    linhas = texto.splitlines()
    if not linhas:
        return pd.DataFrame()

    primeira = linhas[0]
    if "<br>" in primeira:
        cabecalho = primeira.split("<br>", 1)[1]
        conteudo = "\n".join([cabecalho, *linhas[1:]])
    else:
        conteudo = texto

    return pd.read_csv(io.StringIO(conteudo), sep=";", dtype=str)


def coluna_por_nome(df: pd.DataFrame, candidatos: Iterable[str]) -> str:
    mapa = {normalizar_texto(col): col for col in df.columns}
    for candidato in candidatos:
        chave = normalizar_texto(candidato)
        if chave in mapa:
            return mapa[chave]
    raise KeyError(f"Coluna nao encontrada. Candidatas: {list(candidatos)}. Colunas: {list(df.columns)}")


def padronizar_status(situacao: object) -> str:
    s = normalizar_texto(situacao)
    if not s:
        return "ambigua"

    termos_evasao = ["DESIST", "CANCEL", "DESLIG", "JUBIL", "ABANDONO"]
    termos_conclusao = ["FORMADO", "CONCLUIDO", "CONCLU", "CONCLUSAO_CURSO", "APTO_COLACAO_GRAU"]
    termos_censura = ["EM CURSO", "ATIVO", "TRANC", "CADASTRADO", "FORMANDO", "NORMAL"]
    termos_ambigua = ["TRANSFER", "TRANSF", "MOBILIDADE", "FALEC", "REMANEJ", "MUDANCA"]

    if any(t in s for t in termos_ambigua):
        return "ambigua"
    if any(t in s for t in termos_conclusao):
        return "conclusao"
    if any(t in s for t in termos_evasao):
        return "evasao"
    if any(t in s for t in termos_censura):
        return "censura"
    return "ambigua"


def semestre_de_mes(mes: object) -> int | None:
    try:
        mes_int = int(float(str(mes)))
    except (TypeError, ValueError):
        return None
    if 1 <= mes_int <= 6:
        return 1
    if 7 <= mes_int <= 12:
        return 2
    return None


def calcular_tempo_semestres(
    ano_ingresso: object,
    semestre_ingresso: object,
    ano_evento: object,
    semestre_evento: object,
) -> float | None:
    try:
        ai = int(float(str(ano_ingresso)))
        si = int(float(str(semestre_ingresso)))
        ae = int(float(str(ano_evento)))
        se = int(float(str(semestre_evento)))
    except (TypeError, ValueError):
        return None
    if si not in [1, 2] or se not in [1, 2]:
        return None
    return float((ae - ai) * 2 + (se - si) + 1)


def extrair_ano_semestre_arquivo(nome: str) -> tuple[int | None, int | None]:
    normal = normalizar_texto(nome)
    m = re.search(r"([12])_SEMESTRE_(20\d{2})", normal)
    if m:
        return int(m.group(2)), int(m.group(1))
    m = re.search(r"(20\d{2})[-_](1|2)", normal)
    if m:
        return int(m.group(1)), int(m.group(2))
    m = re.search(r"(20\d{2})", normal)
    if m:
        return int(m.group(1)), None
    return None, None


def extrair_ano_mes_unifal(nome: str) -> tuple[int | None, int | None]:
    m = re.search(r"discentes_(20\d{2})_(\d{1,2})", nome)
    if not m:
        return None, None
    return int(m.group(1)), int(m.group(2))


def parse_data_ano_semestre(valor: object) -> tuple[int | None, int | None]:
    if pd.isna(valor) or str(valor).strip() == "":
        return None, None
    texto = fix_mojibake(valor).strip()
    data = pd.to_datetime(texto, errors="coerce", dayfirst=True)
    if pd.isna(data):
        data = pd.to_datetime(texto, errors="coerce", dayfirst=False)
    if pd.isna(data):
        return None, None
    mes = int(data.month)
    return int(data.year), 1 if mes <= 6 else 2


def finalizar_base(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in COLUNAS_BASE_MINIMA:
        if col not in out.columns:
            out[col] = pd.NA
    out = out[COLUNAS_BASE_MINIMA].copy()
    for col in ["ano_ingresso", "semestre_ingresso", "ano_evento", "semestre_evento"]:
        out[col] = pd.to_numeric(out[col], errors="coerce").astype("Int64")
    for col in ["tempo_semestres"]:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    for col in ["evento_evasao", "evento_conclusao", "censura"]:
        out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0).astype(int)
    return out


def salvar_base(df: pd.DataFrame, caminho: Path) -> None:
    garantir_pastas()
    finalizar_base(df).to_csv(caminho, index=False, encoding="utf-8-sig")
