"""Read-only cache validation; output ledger is separate from legacy metadata."""
import json, os
import numpy as np
import xlib as L
from a_run import verified, WEIGHTS, arms, arm_starts, s4, Path
from a_eval import resolve


def main():
    weights=Path.home()/'.claude-science-scratch/weights/vit_b_16_plus_240-laion400m_e31-8fb26589.pt'
    assert L.sha_file(weights)==WEIGHTS
    _,_,pre,_,head=s4.load_source(L.DATA/'S4_BENCH/code/upstream/src','0be0fc5')
    os.chdir(L.X/'A')
    records=[]
    for r in L.rows():
        sid=r['id']; key=L.key(sid); d=L.CACHE/key
        x,_=L.load(sid); z=pre(x); T=len(x); p=int(r['P0'])
        plan=arms(T,p,L.anchor(x,int(r['train_end']),p))
        for path in sorted(d.glob('*.json')):
            m=json.loads(path.read_text()); fam=path.stem
            if fam.startswith('L6_'):
                a=plan[resolve({'arms':plan},'A0' if fam=='L6_W240' else 'C15_Srel')]
                st=arm_starts(a,T,p)[0]
                assert m['id']==sid and m['W']==a['W'] and 'resblocks[5]' in m['layer']
                assert L.sha_file(path.with_suffix('.npy'))==m['sha256']
                assert np.array_equal(st,np.load(d/f'{fam}_starts.npy'))
                assert m['starts_sha']==L.hashlib.sha256(st.tobytes()).hexdigest()
                m['audit']='L6: sha/geometry/hook; no historical input hash'
            else:
                aa=[a for a in plan.values() if a['fam']==fam]
                st=np.unique(np.concatenate([arm_starts(a,T,p)[0] for a in aa]))
                assert m['z_sha']==L.hashlib.sha256(z.tobytes()).hexdigest()
                assert np.array_equal(st,np.load(d/f'{fam}_starts.npy'))
                if m['dtype']=='deleted':
                    m['audit']='ephemeral: geometry and z only'
                else:
                    verified(sid,fam,aa[0]['W'],st,z,m['dtype'],legacy=True)
                    m['audit']='verified' if 'weights' in m else 'verified; legacy weight prefix + pinned loader'
            records.append(dict(m,current_weights=WEIGHTS,commit=head))
    assert len(records)==96, len(records)
    Path('manifest.jsonl').write_text(''.join(json.dumps(m)+'\n' for m in records))
    print('cache audit',len(records))

if __name__=='__main__': main()
