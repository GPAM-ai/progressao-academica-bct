"""Validate published notebooks without accessing student records or training."""
from pathlib import Path
import ast
import hashlib
import json
import re
import subprocess
import sys

import nbformat
from IPython.core.inputtransformer2 import TransformerManager

ROOT = Path(__file__).resolve().parents[1]
manifest = json.loads((ROOT/'docs/manifesto_notebooks.json').read_text(encoding='utf-8'))
transform = TransformerManager()
figures = 0
cells = 0
for path in (ROOT/'notebooks').glob('*.ipynb'):
    raw = path.read_text(encoding='utf-8')
    assert not re.search(r'[A-Za-z]:[\\/]+Users[\\/]|file:///', raw, re.I), path.name
for entry in manifest:
    path = ROOT/'notebooks'/entry['arquivo']
    assert hashlib.sha256(path.read_bytes()).hexdigest() == entry['publicado_sha256'], path.name
    nb = nbformat.read(path, as_version=4)
    nbformat.validate(nb)
    notebook_figures = 0
    for cell in nb.cells:
        if cell.cell_type == 'code':
            ast.parse(transform.transform_cell(cell.source))
            cells += 1
        for out in cell.get('outputs', []):
            assert out.output_type != 'error', path.name
            notebook_figures += 'image/png' in out.get('data', {})
            text = out.get('text', '') + '\n'.join(
                value for mime, value in out.get('data', {}).items() if mime.startswith('text/'))
            assert not re.search(r'UNIFESP_[a-f0-9]{12,}|\b\d{3}\.\d{3}\.\d{3}-\d{2}\b', text), path.name
            assert not re.search(r'[A-Za-z]:[\\/]+Users[\\/]', text), path.name
    assert notebook_figures == entry['figuras_preservadas'], path.name
    figures += notebook_figures

for path in (ROOT/'notebooks').glob('*.py'):
    tree = ast.parse(path.read_text(encoding='utf-8'))
    for node in ast.walk(tree):
        imports = [a.name for a in node.names] if isinstance(node, ast.Import) else (
            [node.module] if isinstance(node, ast.ImportFrom) and node.module else [])
        for name in imports:
            if name.startswith('bct_'):
                assert (ROOT/'notebooks'/f'{name}.py').exists(), f'Missing {name}'

tracked = subprocess.check_output(['git','ls-files','--cached'], cwd=ROOT, text=True).splitlines()
for name in tracked:
    assert not name.startswith(('dados_brutos/','dados_processados/','dados_privados/')), name
    assert Path(name).suffix not in {'.joblib','.pkl','.pickle'}, name

print(f'OK: {len(manifest)} notebooks; {cells} celulas de codigo validas; {figures} figuras preservadas.')
print('Validacao estrutural; nao reexecuta treinamentos ou testes estatisticos.')
