"""Check the working Markdown, IEEE-style numbering and source crosswalk (Python 3.10+)."""
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from check_appendices import check_markdown, document
from check_tables import require


def citations(body):
    # Numeric citations start at one. Intervals such as [0,1] are not citations.
    for match in re.finditer(r'\[([1-9]\d*)\](?:–\[([1-9]\d*)\])?(?!\()', body):
        first = int(match[1])
        last = int(match[2] or first)
        require(first <= last, 'Reversed citation range')
        yield from range(first, last + 1)


def bibliography(body, references):
    bib = (HERE / 'references.bib').read_text(encoding='utf-8')
    keys = re.findall(r'^@\w+\{([^,]+),', bib, re.M)
    notes = re.findall(r'^\|(\d+)\|`([^`]+)`\|', document('LITERATURE_NOTES'), re.M)
    entries = re.findall(r'^\[(\d+)\] (.+)$', references, re.M)
    require(len(keys) == len(set(keys)) > 0, 'Missing or repeated BibTeX key')
    require(notes == [(str(i), k) for i, k in enumerate(keys, 1)], 'Check reading log vs BibTeX')
    sequence = list(range(1, len(keys) + 1))
    require([int(n) for n, _ in entries] == sequence, 'Check numbered bibliography')
    require(list(dict.fromkeys(citations(body))) == sequence, 'Check citation order or coverage')
    require(not re.search(r'\[[1-9]\d*(?:[,–]\d+)+\]', body), 'Legacy grouped citation')
    records = re.split(r'(?m)^@\w+\{[^,]+,', bib)[1:]
    for (n, entry), record in zip(entries, records):
        fields = dict(re.findall(r'^\s*(doi|url)\s*=\s*\{([^}]+)\}', record, re.M))
        locator = fields.get('doi') or fields.get('url')
        require(locator and locator.lower() in entry.lower(), f'Check DOI or URL in [{n}]')
    print(f'{len(keys)} references: first citations, identifiers, BibTeX and reading log OK')


def structure(body):
    primary = ['I', 'II', 'III', 'IV', 'V', 'VI', 'VII', 'VIII']
    sections = re.findall(r'^## ([IVX]+)\.　', body, re.M)
    require(sections == primary, 'Primary section numbers')
    targets = set(primary)
    for block in re.split(r'(?m)^## ', body)[1:]:
        if block.startswith('附錄'):
            continue
        section = block.split('.')[0]
        letters = re.findall(r'^### ([A-Z])\.　', block, re.M)
        require(letters == list('ABCDEFGHIJKLMNOPQRSTUVWXYZ'[:len(letters)]), section)
        targets.update(f'{section}-{letter}' for letter in letters)
    for label in re.findall(r'第 ([IVX]+(?:-[A-Z])?) 節', body):
        require(label in targets, f'Section {label}')
    tags = re.findall(r'\\tag\{(\d+)\}', body)
    require(tags == list(map(str, range(1, 26))), 'Equation sequence')
    require(body.splitlines().count('$$') == 2 * len(tags), 'Display math delimiters')
    require(all(x in tags for x in re.findall(r'式 \(([\d.]+)\)', body)), 'Equation reference')
    tables = re.findall(r'^\*\*表 (\S+?)　', body, re.M)
    require(tables == ['I', 'II', 'III', 'IV', 'V', 'A.1', 'A.2', 'B.1', 'D.1', 'D.2', 'D.3'], 'Table captions')
    require(len(re.findall(r'^\|---', body, re.M)) == len(tables), 'Table count')
    figures = re.findall(r'^\*\*圖 (\S+?)　', body, re.M)
    require(figures == ['1', '2', '3', '4', '5', '6', 'C.1', 'C.2', 'C.3'], 'Figure captions')
    paths = re.findall(r'^!\[[^\n]+\]\((figures/[^)]+)\)', body, re.M)
    require(len(paths) == len(set(paths)) == len(figures), 'Figure count')
    require(all((HERE / name).is_file() for name in paths), 'Missing figure')
    print(f'{len(primary)} sections, {len(tags)} equations, {len(tables)} tables, {len(paths)} figures OK')


def evidence(body):
    register = document('EVIDENCE').split('## 等待證據')[0]
    allowed = re.findall(r'^\|(E\d+[a-z]?)\|', register, re.M)
    require(all(re.fullmatch(r'E[1-8][a-z]?', tag) for tag in allowed), 'Only E1–E8 and their subentries')
    require(len(allowed) == len(set(allowed)), 'Repeated evidence ID')
    tags = re.findall(r'<!-- (E[^>]+) -->', body)
    cited = {key for tag in tags for key in re.split('[ –]', tag)}
    require(cited and cited <= set(allowed), f'Unknown evidence: {sorted(cited - set(allowed))}')
    visible = re.sub(r'<!--.*?-->', '', body, flags=re.S)
    require(not re.search(r'(?<![a-zA-Z])E[1-9]\d*[a-z]?\b', visible), 'Visible editorial tag')
    print(f'{len(cited)} distinct cited evidence IDs resolved in the approved register')


if __name__ == '__main__':
    check_markdown()
    body, references = document('MANUSCRIPT').split('\n## 參考文獻\n')
    bibliography(body, references)
    structure(body)
    evidence(body)
