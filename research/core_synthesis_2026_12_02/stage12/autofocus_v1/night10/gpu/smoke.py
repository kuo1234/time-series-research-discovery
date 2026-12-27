"""One-pass smoke test via the shared runner: smoke.py PLAN_SHA NIGHT08_RUN.

Reuse the real forward outputs for a small case to compare against the pinned
long_map. The reference sees dummy inputs and never renders or invokes CLIP.
"""
import ast
import os
from pathlib import Path
import sys
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
if not __debug__ or any(os.getenv(k) != '1' for k in
                        ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')):
    raise RuntimeError('check execution budget')
os.environ.update(NX_DEV='cuda', HF_HUB_OFFLINE='1', CUDA_CACHE_DISABLE='1',
                  TEMP=os.getcwd(), TMP=os.getcwd(), TORCH_HOME=os.getcwd(),
                  HF_HOME=os.getcwd(), MPLCONFIGDIR=os.getcwd())
import cache


def main(pin, reference):
    source = Path(reference).read_bytes()
    cache.require(cache.digest(source) == '0a039261f24f4fda59d870c39369690c49298aab35715efeabf1f34b05d171da',
                  'reference digest')
    fn = next(f for f in ast.parse(source).body if isinstance(f, ast.FunctionDef) and f.name == 'long_map')
    original = cache.long_map

    def compare(z, w, code, plan, bill):
        if len(z) > 4000 or any(Path('parts').glob(f'{code}.{w}.*')):
            return original(z, w, code, plan, bill)
        batches = []
        encode = cache.encode

        def capture(images):
            h = encode(images)
            batches.append(h)
            return h

        cache.encode = capture
        try:
            actual = original(z, w, code, plan, bill)
        finally:
            cache.encode = encode
        env = dict(eng=SimpleNamespace(starts_of=cache.eng.starts_of, raster=lambda _: None),
                   np=cache.np, torch=cache.torch, F=cache.F, encode=lambda *_: batches.pop(0))
        exec(compile(ast.Module([fn], []), 'reference', 'exec'), env)
        expected = env['long_map'](cache.np.zeros(len(z)), w)
        cache.require(not batches and cache.np.array_equal(actual, expected), 'reference mismatch')
        before = bill.copy()
        restored = original(z, w, code, plan, bill)
        cache.require(cache.np.array_equal(actual, restored)
                      and bill['restored'] - before['restored'] == len(actual)
                      and all(before[k] == bill[k] for k in cache.TOTAL), 'checkpoint replay')
        print('EXACT reference + checkpoint', w, len(actual))
        return actual

    cache.long_map = compare
    cache.work('smoke', pin)


if __name__ == '__main__':
    main(*sys.argv[1:])
