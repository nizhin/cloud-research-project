"""Build lora_cache.ipynb from the percent-format part files in this folder (p01_*.py, p02_*.py, ...).
Cells start with '# %%' (code), '# %% [markdown]' (markdown) or '# %% tags=["parameters"]' (papermill parameters)."""
import json
import re
import sys
from pathlib import Path

src_dir = Path(__file__).parent
out = Path(sys.argv[1])
cells = []


def flush(kind, tags, lines):
    while lines and not lines[-1].strip():
        lines.pop()
    while lines and not lines[0].strip():
        lines.pop(0)
    if not lines:
        return
    if kind == 'markdown':
        lines = [re.sub(r'^# ?', '', l) for l in lines]
    text = '\n'.join(lines)
    src = [l + '\n' for l in text.split('\n')]
    src[-1] = src[-1].rstrip('\n')
    cell = {'cell_type': kind, 'metadata': {'tags': tags} if tags else {}, 'source': src}
    if kind == 'code':
        cell.update(execution_count=None, outputs=[])
    cell['id'] = f'c{len(cells):03d}'
    cells.append(cell)


for part in sorted(src_dir.glob('p[0-9][0-9]_*.py')):
    kind, tags, lines = None, [], []
    for line in part.read_text(encoding='utf-8').split('\n'):
        if line.startswith('# %%'):
            if kind:
                flush(kind, tags, lines)
            kind = 'markdown' if '[markdown]' in line else 'code'
            m = re.search(r'tags=(\[.*\])', line)
            tags = json.loads(m.group(1)) if m else []
            lines = []
        elif kind:
            lines.append(line)
    if kind:
        flush(kind, tags, lines)

nb = {'cells': cells, 'metadata': {
    'kernelspec': {'display_name': 'Python 3 (ipykernel)', 'language': 'python', 'name': 'python3'},
    'language_info': {'name': 'python'}}, 'nbformat': 4, 'nbformat_minor': 5}
out.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
print(f'{out}: {len(cells)} cells')
