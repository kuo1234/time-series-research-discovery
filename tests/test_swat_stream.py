import hashlib
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from tools.swat_stream import parse_workbook, normalize_labels,_timestamp


TAGS = ['FIT101','LIT101','MV101','P101','P102','AIT201','AIT202','AIT203','FIT201','MV201','P201','P202','P203','P204','P205','P206','DPIT301','FIT301','LIT301','MV301','MV302','MV303','MV304','P301','P302','AIT401','AIT402','FIT401','LIT401','P401','P402','P403','P404','UV401','AIT501','AIT502','AIT503','AIT504','FIT501','FIT502','FIT503','FIT504','P501','P502','PIT501','PIT502','PIT503','FIT601','P601','P602','P603']


def workbook(path, label='unsupported-token', shared_timestamp=False, shared_numeric=False, absolute_target=False):
    strings = ['Timestamp', *TAGS, 'Normal/Attack', ' normal ', label, '01/02/2020 12:00:00 AM', '1.25']
    ss = '<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">' + ''.join(f'<si><t>{x}</t></si>' for x in strings) + '</sst>'
    # Header at row 2; one sparse row with a missing numeric cell. Label is a shared-string ref.
    def colname(n):
        out = ''
        while n:
            n, rem = divmod(n - 1, 26); out = chr(65 + rem) + out
        return out
    header = ''.join(f'<c r="{colname(i+1)}2" t="s"><v>{i}</v></c>' for i in range(53))
    row = (f'<c r="A3" t="s"><v>{len(strings)-2}</v></c>' if shared_timestamp else
           '<c r="A3" t="inlineStr"><is><t>01/02/2020 12:00:00 AM</t></is></c>')
    row += (f'<c r="B3" t="s"><v>{len(strings)-1}</v></c>' if shared_numeric else '<c r="B3"><v>1.25</v></c>')
    row += '<c r="D3"><v>2</v></c>'
    row += f'<c r="BA3" t="s"><v>{len(strings)-3}</v></c>'
    sheet = f'<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><dimension ref="A1:BA3"/><sheetData><row r="2">{header}</row><row r="3">{row}</row></sheetData></worksheet>'
    with ZipFile(path, 'w') as z:
        z.writestr('xl/sharedStrings.xml', ss)
        z.writestr('xl/workbook.xml', '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><sheets><sheet name="Data" sheetId="1" r:id="rId1"/></sheets></workbook>')
        target = '/xl/worksheets/sheet1.xml' if absolute_target else 'worksheets/sheet1.xml'
        z.writestr('xl/_rels/workbook.xml.rels', f'<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Target="{target}" Type="x"/></Relationships>')
        z.writestr('xl/worksheets/sheet1.xml', sheet)


class StreamParserTests(unittest.TestCase):
    def test_modern_excel_epochs_and_explicit_iso_datetime(self):
        expected=1580515200
        self.assertEqual(_timestamp('43862','n',False),expected)
        self.assertEqual(_timestamp('42400','n',True),expected)
        self.assertEqual(_timestamp('2020-02-01T00:00:00','d',False),expected)

    def test_sparse_values_and_unresolved_label_reference(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'sample.xlsx'; workbook(p)
            digest = hashlib.sha256(p.read_bytes()).hexdigest()
            result = parse_workbook(p, Path(d) / 'out', digest, allow_labels=False)
            self.assertEqual(result['header_row'], 2)
            self.assertEqual(result['row_count'], 1)
            self.assertEqual(result['label_counts'], None)
            self.assertEqual(result['label_refs_path'], str(Path(d) / 'out.label_refs.npy'))
            self.assertEqual(int(np.load(result['label_refs_path'])[0]), 54)

    def test_labels_decode_only_when_explicitly_allowed(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'sample.xlsx'; workbook(p, label=' normal ')
            digest = hashlib.sha256(p.read_bytes()).hexdigest()
            result = parse_workbook(p, Path(d) / 'allowed', digest, allow_labels=True)
            self.assertEqual(result['label_counts'], {'normal': 1, 'attack': 0})
            self.assertEqual(normalize_labels([' normal ', 'ATTACK']).dtype.name, 'int8')

    def test_shared_string_timestamp_and_numeric_cell_and_absolute_sheet_target(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'sample.xlsx'; workbook(p, shared_timestamp=True, shared_numeric=True, absolute_target=True)
            digest = hashlib.sha256(p.read_bytes()).hexdigest()
            result = parse_workbook(p, Path(d) / 'shared', digest, allow_labels=False)
            self.assertEqual(int(np.load(result['numeric_path'])[0, 0]), 1)
            self.assertEqual(int(np.load(result['timestamps_path'])[0]), 1580515200)
            self.assertEqual(result['tag_kinds']['PIT501'], 'measurement')

    def test_wrong_hash_precedes_zip_parsing(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'bad.xlsx'; p.write_bytes(b'not a zip')
            with self.assertRaisesRegex(ValueError, 'SHA-256'):
                parse_workbook(p, Path(d) / 'out', '0' * 64, allow_labels=False)

    def test_normalize_only_exact_label_tokens(self):
        self.assertEqual(normalize_labels([' normal ', 'ATTACK']).tolist(), [0, 1])
        with self.assertRaises(ValueError): normalize_labels(['normal-ish'])


if __name__ == '__main__':
    unittest.main()
