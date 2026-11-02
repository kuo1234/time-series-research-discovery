"""Bounded official HAI acquisition, no model scoring or label-driven selection."""
import csv
import hashlib
import io
import json
from pathlib import Path
import urllib.request
import numpy as np

REV='2a814cebc9a66b06c9e5cd545e2d72e65d383737'
FILES={'train1.csv':(53190281,'63383690ffc5344ba68a019c7000854a4d341a22d743ac035f5207072a197b33'),
       'test2.csv':(46616720,'b2ba5d6665deee1c86870a3970417b51a3e640a2cc18b9f8de2d6d8a21979923')}


def acquire():
    root=Path(__file__).resolve().parents[1]/'experiments/routes_review'
    private=root/'private';private.mkdir(parents=True,exist_ok=False)
    evidence={'revision':REV,'source':'icsdataset/hai official Git LFS','total_downloaded':0,'files':{},
              'license':'README License CC BY-SA4.0; embedded metadata CC BY4.0 inconsistency preserved; no raw redistribution',
              'selection':'train1 normal then chronological test2; fixed by filename and dates, no scores observed'}
    try:
        for name,(size,expected) in FILES.items():
            url=f'https://media.githubusercontent.com/media/icsdataset/hai/{REV}/hai-22.04/{name}'
            path=private/name;h=hashlib.sha256();n=0
            with urllib.request.urlopen(url,timeout=60) as response,path.open('xb') as f:
                while True:
                    b=response.read(min(1048576,160*1048576-evidence['total_downloaded']))
                    if not b:break
                    n+=len(b);evidence['total_downloaded']+=len(b)
                    if evidence['total_downloaded']>=160*1048576:raise ValueError('Download cap')
                    f.write(b);h.update(b)
            if n!=size or h.hexdigest()!=expected:raise ValueError('Official LFS size/hash mismatch')
            with path.open() as f:header=next(csv.reader(f))
            for c in ['timestamp','P1_FT03','P1_PIT01','Attack']:
                if c not in header:raise ValueError('Missing fixed column '+c)
            # CSV header only: no attack row labels inspected at acquisition.
            evidence['files'][name]={'bytes':n,'sha256':h.hexdigest(),'url':url,'columns':header,'data_rows_not_read':True}
        (root/'acquisition.json').write_text(json.dumps(evidence,indent=2)+'\n')
    except BaseException as exc:
        evidence['failure']=str(exc);(root/'acquisition_failure.json').write_text(json.dumps(evidence,indent=2)+'\n');raise
    print('Official HAI hash/header verified',evidence['total_downloaded'])


if __name__=='__main__':acquire()
