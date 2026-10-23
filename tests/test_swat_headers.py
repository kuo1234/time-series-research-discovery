import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile
from tools.inspect_swat_headers import inventory, NS


class HeaderTests(unittest.TestCase):
    def fixture(self, path, row):
        tags = ['Timestamp','FIT101','LIT101'] + [f'X{i:03d}' for i in range(49)] + ['Normal/Attack']
        strings = ['dictionary-entry']*130 + tags
        xml = '<sst xmlns="'+NS[1:-1]+'">'+''.join('<si><t>'+s+'</t></si>' for s in strings)+'</sst>'
        cells = ''.join(f'<c t="s"><v>{130+i}</v></c>' for i in range(53))
        sheet = f'<worksheet xmlns="{NS[1:-1]}"><dimension ref="A1:BA3"/><sheetData><row r="{row}">{cells}</row></sheetData></worksheet>'
        with ZipFile(path,'w') as z:
            z.writestr('xl/sharedStrings.xml',xml)
            z.writestr('xl/worksheets/sheet1.xml',sheet)

    def test_late_shared_string_header_is_found(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'fixture.xlsx'; self.fixture(path,2)
            result=inventory(path)
            self.assertEqual(result['process_tags'],51)
            self.assertFalse(result['worksheet_label_cells_read'])

    def test_sparse_row_three_header_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'fixture.xlsx'; self.fixture(path,3)
            with self.assertRaises(ValueError): inventory(path)


if __name__ == '__main__':
    unittest.main()
