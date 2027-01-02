from base import *
q=get('../night06/seal.json','fc92e57a7ff2442e5d3d62dd8fbeb65d5d2bc412843add7c6a2b90de6df499ec');data=get('../night06/pred.json',q['data']);records=data['records']
tasks=get('../night04/gpu.json','55f81b30d0d0de019bf10a440616cd7cd13920f97f3286c185a3ce9677fadf17');assert tasks.keys()==records.keys() and len(tasks)==52
for k,t in tasks.items():
    t['centers']=[z['pair'][1] for z in records[k][2:]];assert len(set(t['centers']))==2
print(put('request.json',tasks))
