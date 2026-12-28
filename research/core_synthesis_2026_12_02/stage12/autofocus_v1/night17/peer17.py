"""Private CPU scoring endpoint. Sealed predictions in memory, local VP4 labels only."""
import ast,hashlib,io,json,os,sys,time
from pathlib import Path

PINS=("712c705eb69d05ea7eae160cadad263b7ae7e3c5a07ef1ebfb71cf38139e48bf",
      "ae1a178dbfd5a144aa7c701d3ab854686f758d7b7322d0e47fd04640e8568592")
OPEN="320068e9b472db75821bd257a4fd3117d214e4b0517dadaccd543fb6190e3ce3"
NEW="R17 R17_SHORT R17_LONG R17_SHIFT T17 RT17 A17".split()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def function(path,name,env):
    node,=[x for x in ast.parse(path.read_bytes()).body if isinstance(x,ast.FunctionDef) and x.name==name]
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),"exec"),env)
    return env[name]


def main(owner,code):
    home=Path.home()
    assert __debug__ and digest(Path(__file__))==code
    assert digest(home/"scorecache02/cache.py")=="f0c31b4201bb88f11f2fb66aa0b1d9eaf83ed770b7a0210aec60ba3a13338ca6"
    sys.path[:0]=[str(home/p) for p in ("scorecache02","vit_parallel4/code","s12-tsb-env/upstream")]
    import cache as c
    import numpy as np
    path=home/"vit_parallel4/post/native4.py"
    judge=Path(__file__).with_name("judge13.py")
    assert digest(path)==c.NATIVE and digest(judge)=="2657113e33392ab0bf7d4eb8f015657ab1c375fdaad1eea5599cfbb081754c84"
    evaluate=function(path,"evaluate",dict(time=time,np=np,fastvus=c.fastvus,
        average_precision_score=c.average_precision_score,get_metrics=c.metrics.get_metrics))
    native=function(judge,"native",dict(np=np))
    root=home/"vit_parallel4/private/batch/REAL"
    manifest=c.read(root/"manifest.json",PINS[int(owner)])
    labels={v:k for k,v in manifest["truth"].items()}
    assert manifest["sealed"]<=manifest["opened"] and manifest["stage"]=="REAL"
    print("READY17",code,flush=True)
    stream=sys.stdin.buffer
    for line in stream:
        req=json.loads(line)
        assert req["open"]==OPEN and 0<req["bytes"]<100000000
        blob=stream.read(req["bytes"])
        assert c.digest(blob)==req["pred"]
        lab=root/"labels"/(labels[req["truth"]]+".npz")
        assert digest(lab)==req["truth"]
        with np.load(lab,allow_pickle=False) as z:
            y=z["y"].astype(int)
            w=int(z["w"])
            assert w==z["w"] and np.array_equal(y,z["y"]) and y.shape==(req["n"],)
        result={}
        with np.load(io.BytesIO(blob),allow_pickle=False) as z:
            assert z.files==NEW
            for a in NEW:
                x=z[a]
                assert x.dtype==np.float64 and x.shape==y.shape and np.isfinite(x).all()
                h=c.digest(x)
                if h in req["known"] or h in result:
                    continue
                v=evaluate(x,y,w,False)
                assert v.pop("status")=="OK"
                v.pop("seconds")
                c.validate("native",v)
                opt=native(y,x,w,c.basic_metrics.generate_curve)
                norm=(x-x.min())/np.ptp(x) if np.ptp(x) else np.zeros_like(x)
                point=c.basic_metrics.basic_metricor().metric_PointF1(y,norm,preds=None)
                err=[abs(v["VUS-PR"]-opt),abs(v["AP"]-v["AUC-PR"]),abs(v["Standard-F1"]-float(point)),abs(v["check"])]
                assert max(err)<=1e-9
                result[h]=dict(curve=h,metrics=v,opt=opt,errors=err,state="MISS",independent="new")
        print("RESULT17",c.encode(dict(req=req,result=result,env=c.digest(c.encode(c.ENV).encode()))),flush=True)


if __name__=="__main__":
    main(*sys.argv[1:])
