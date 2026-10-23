"""Inspect XLSX headers and declared dimensions, never iterate data rows."""
import json
import re
from pathlib import Path
from zipfile import ZipFile
import xml.etree.ElementTree as ET

NS = '{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'


def inventory(path):
    with ZipFile(path) as archive:
        # Shared-string position is unrelated to worksheet row position.
        # Read only that metadata table, retaining tag/header strings; never
        # search worksheet data rows to infer the header or labels.
        if archive.getinfo('xl/sharedStrings.xml').file_size > 64*1024*1024:
            raise ValueError('Shared string table exceeds inspection cap')
        strings = {}
        index = 0
        with archive.open('xl/sharedStrings.xml') as source:
            for _, item in ET.iterparse(source, events=('end',)):
                if item.tag == NS+'si':
                    text = ''.join(t.text or '' for t in item.iter(NS+'t'))
                    if text.strip() in ('Timestamp','Normal/Attack') or re.fullmatch(r'[A-Z]+[0-9]{3}',text.strip()):
                        strings[index] = text
                    index += 1
                    item.clear()
        header = None
        dimension = None
        with archive.open('xl/worksheets/sheet1.xml') as source:
            for event, item in ET.iterparse(source, events=('start','end')):
                if event == 'start' and item.tag == NS+'row' and int(item.attrib['r']) > 2:
                    raise ValueError('No expected header in first two rows; stop')
                if event != 'end':
                    continue
                if item.tag == NS+'dimension':
                    dimension = item.attrib['ref']
                if item.tag == NS+'row':
                    fields = []
                    for cell in item.findall(NS+'c'):
                        value = cell.find(NS+'v')
                        if cell.attrib.get('t') == 's' and value is not None:
                            idx = int(value.text)
                            fields.append(strings.get(idx))
                        else:
                            fields.append(None)
                    if any(v and v.strip() == 'FIT101' for v in fields):
                        header = {'row':int(item.attrib['r']), 'fields':fields}
                        break
                    if int(item.attrib['r']) >= 2:
                        raise ValueError('No expected header in first two rows; stop')
                    item.clear()
        if header is None:
            raise ValueError('Header missing')
        tags = [s.strip() for s in header['fields'] if s and s.strip() not in ('Timestamp','Normal/Attack')]
        assert len(tags) == 51 and 'FIT101' in tags and 'LIT101' in tags
        return {'file':path.name,'sheet1_declared_dimension':dimension,'header':header,
                'process_tags':len(tags),'expected_pair_present':True,
                'worksheet_label_cells_read':False,'shared_strings_scanned':True,
                'shared_string_label_tokens_retained':False,'actual_row_count':'NOT_SCANNED',
                'timestamp_continuity':'NOT_SCANNED','official_equivalence':'UNVERIFIED'}


if __name__ == '__main__':
    root = Path(__file__).resolve().parents[1]/'experiments/swat_kaggle'
    results = [inventory(p) for p in sorted((root/'inputs').glob('*.xlsx'))]
    assert len(results) == 2
    (root/'header_inventory.json').write_text(json.dumps(results,indent=2)+'\n')
    print(json.dumps([{k:v for k,v in r.items() if k!='header'} for r in results]))
