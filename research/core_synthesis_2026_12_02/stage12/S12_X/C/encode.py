import csv, hashlib, json, sys, time, resource, os
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

root = Path.home()/'core2612'
cache = Path('cache')


def inputs(real):
    if not real:
        import fixture
        for p, seed in [(120, 0), (240, 1), (120, 2), (240, 3)]:
            for kind in ('alternate','missing','duplicate','stretch','compress','swap','jitter','normal','normalAB'):
                s = fixture.generate({'normal':'swap','normalAB':'alternate'}.get(kind,kind),
                    period=p, seed=seed, cycles=32, event_cycle=20, control=kind.startswith('normal'))
                yield f'{kind}_{seed}',s.x,s.y,12*p,p,s.boundaries,kind
        return
    periods = {r['id']:r for r in csv.DictReader(open('periods.csv'))}
    for r in csv.DictReader(open('selected.csv')):
        sid = r['id']
        assert periods[sid]['P0']==r['P0']
        key = hashlib.sha256(sid.encode()).hexdigest()[:24]
        with np.load(root/f'S4_BENCH/data/series/{key}.npz') as d:
            assert d['id'].item()==sid
            x,y=d['x'].ravel().astype(float),d['label'].ravel().astype(bool)
        p=int(r['P0'])
        for offset in (0,round(p/4)):
            name=sid.split('::')[1][:3]+('_shift' if offset else '')
            yield name,x,y,int(r['train_end']),p,np.arange(offset,len(x)+1,p),r['group_id']


def render(z,edges,k):
    # S12_PERIOD/visual.render with explicit ends (variable oracle spans).
    fig=Figure(figsize=(2.4,2.4),dpi=100)
    canvas=FigureCanvasAgg(fig)
    ax=fig.add_axes([0,0,1,1])
    line,=ax.plot([],[],linestyle='-',linewidth=1,marker='*',markersize=.1,color='black')
    ax.set(ylim=(0,1),xticks=[],yticks=[])
    for a,b in zip(edges,edges[k:]):
        assert b-a>=8
        line.set_data(np.arange(a,b,dtype=float),z[a:b])
        ax.set_xlim(a,b-1)
        canvas.draw()
        yield np.asarray(canvas.buffer_rgba())[:,:,:3].transpose(2,0,1).astype('f')/255


def encode(real):
    import torch, encode_s7_tokens as enc
    from itertools import islice
    enc.MEMORY_FRACTION=.24
    torch.cuda.set_per_process_memory_fraction(.24)
    args=SimpleNamespace(harness_dir=root/'S7/code',upstream_src=root/'S4_BENCH/code/upstream/src',
        expected_commit='0be0fc5',weights=Path.home()/'.claude-science-scratch/weights/vit_b_16_plus_240-laion400m_e31-8fb26589.pt')
    _,_,_,model,_,_,commit,sha,_=enc.load_encoder(args)
    os.chdir(Path(__file__).resolve().parent)
    cache.mkdir(exist_ok=True)
    for name,x,y,cut,p,e,group in inputs(real):
        z=(x-x[:cut].min())/(np.ptp(x[:cut]) or 1)
        for k in (1,3,5):
            path=cache/f'{name}_{k}.npy'
            meta=path.with_suffix('.json')
            digest=hashlib.sha256(z.tobytes()+e.tobytes()).hexdigest()
            if meta.exists() and path.exists():
                assert json.loads(meta.read_text())['digest']==digest
                continue
            if p<8 or len(e)<=k or e[k]>cut:
                continue
            t=time.perf_counter()
            cpu=time.process_time()
            torch.cuda.reset_peak_memory_stats()
            m=np.lib.format.open_memmap(path,mode='w+',dtype='f',shape=(len(e)-k,15,15,896))
            images=render(z,e,k)
            gpu=0.
            for i in range(0,len(m),32):
                batch=torch.from_numpy(np.stack(list(islice(images,32)))).cuda()
                start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                start.record()
                with torch.no_grad():
                    patch=model.encode_image(batch,16,use_mask=False)[2]
                end.record()
                m[i:i+len(batch)]=patch.reshape(-1,15,15,896).float().cpu().numpy()
                gpu+=start.elapsed_time(end)/1000
            m.flush()
            meta.write_text(json.dumps(dict(digest=digest,commit=commit,weights=sha,views=len(m),
                starts=e[:-k].tolist(),W=(e[k:]-e[:-k]).tolist(),S=np.diff(e[:-k]).tolist(),
                publish=(e[k:]-1).tolist(),seconds=time.perf_counter()-t,cpu=time.process_time()-cpu,
                gpu_s=gpu,peak_gpu=torch.cuda.max_memory_allocated(),bytes=m.nbytes,
                rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)))
            del m
        print('encoded',name)


if __name__=='__main__':
    encode(sys.argv[1]=='real')
