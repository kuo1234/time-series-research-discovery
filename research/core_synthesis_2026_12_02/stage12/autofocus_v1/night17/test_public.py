"""Mutation tests run beside the public verifier, without touching any original file."""
import sys,csv,tempfile,shutil
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import verify_public as v


def reject(fn):
    try:
        fn()
    except (KeyError,ValueError):
        return
    raise AssertionError("changed copy accepted")


def test(root):
    with tempfile.TemporaryDirectory() as temp:
        v.ROOT=Path(temp)
        for file in root.glob("*.csv"):
            shutil.copyfile(file,v.ROOT/file.name)
        shutil.copyfile(root/"cluster_check.json",v.ROOT/"cluster_check.json")
        rank,alarm,loc=v.native(),v.alarms(),v.location()
        def stats():
            v.clusters(rank,alarm,loc)
        stats()
        v.limits()
        v.synthetic()
        cases=[("ranking","VUS-PR",v.native),("outside","paid",v.location),("alarm","normal",v.alarms),
               ("capacity","exact_optimal",v.limits),("oracle","eligible",v.limits),
               ("cluster","total",stats),("gpu_controls","paid",v.synthetic)]
        for name,f,fn in cases:
            path=v.ROOT/(name+".csv")
            with path.open(newline="") as stream:
                reader=csv.DictReader(stream)
                rows=list(reader)
            i=1 if name=="oracle" else 0
            rows[i][f]="999999999"
            with path.open("w",newline="") as stream:
                writer=csv.DictWriter(stream,fieldnames=reader.fieldnames)
                writer.writeheader()
                writer.writerows(rows)
            reject(fn)
            shutil.copyfile(root/path.name,path)
        print("PASS",len(cases),"scientific mutation tests")


if __name__=="__main__":
    test(Path(sys.argv[1]))
