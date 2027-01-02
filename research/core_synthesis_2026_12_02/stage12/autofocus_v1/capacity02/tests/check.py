"""Standard library regression suite, artificial data only."""
import sys, pathlib
if not __debug__: raise RuntimeError('assertions required')
here=pathlib.Path(__file__).resolve().parent
sys.path[:0]=[str(here),str(here.parent/'src')]
from enum_cases import verify, fixture
from proof import dual, flow_cut, match, solve
from independent import validate_points, check_cut, check_conflict, minimal
from retention import hall
from loo import verify as loo

def refuse(fn,*args):
    try: fn(*args)
    except (AssertionError,ValueError,KeyError):return
    raise ValueError('bad case admitted')

def main():
    verify()
    ev,ids=fixture([1]*60+[0]+[1]*61+[0,1]);assert [b-a for a,b in ev]==[60,61,1]
    assert dual([(60,61),(123,124)],ev,ids)[0]==[{}, {2:[123,1]}]
    assert [3,4,4].index(max([3,4,4]))==1
    for a,b,want in [({0,1,2},{3},(1,2,1)),({0,1},{2,3},(2,3,1)),({3},{0,1,2},(1,1,0))]:
        assert tuple(len(match([a,b],q,{0,1,2})) for q in [[1,1],[2,1],[1,0]])==want
    assert [len(match([{0,1},set()],q,{0,1})) for q in [[2,1],[1,2]]]==[2,1]
    assert len(match([{0},{0}],[1,1],{0}))==1 and len(match([{0},{0}],[0,0],set()))==0
    assert set(match([{0,1}],[1],{0,1}).values())=={0} and len(match([{0,1}],[1],{1}))==1
    assert set(match([{0,1},{0}],[1,1],{0,1},{0}).values())=={0,1}
    assert len(match([{0},{0}],[1,1],{0,1},{0}))==1
    assert len(match([{0,1},{0},{2}],[1]*3,{0,1},{0}))-1==1
    h=hall([{0,1}],{0,1});assert check_conflict(h,[{0,1}],{0,1})==1
    refuse(match,[{0,1}],[1],{0,1},{0,1});refuse(check_conflict,h,[{0,1},{1}],{0,1})
    assert check_conflict(hall([],{0}),[],{0})==1
    for need in [{0},{1}]:refuse(validate_points,[1-next(iter(need))],[(0,2)],[0,1],need)
    for bad in [[0],[0,0],[1,0]]:refuse(validate_points,bad,[(0,1),(1,2)],[0,1],set())
    refuse(dual,[(0,5),(1,3)],[(4,5)],[-1]*4+[0]);refuse(dual,[(0,1),(1,2)],[(0,1),(1,2)],[1,0]);refuse(dual,[(0,3)],[(0,1)],[0,-1,1])
    base=[{0,1},{0}];c=flow_cut(base,[1,1],{0,1});assert check_cut(c,base,{0,1})==2
    refuse(check_cut,dict(c,cut=3),base,{0,1});refuse(check_cut,c,base+[set()],{0,1})
    for rows in [base[::-1],[{6,9},{9}],[{6,9,9},{9}]]:assert len(match(rows,[1,1],set.union(*rows)))==2
    assert valid_pair([0])==valid_pair([1]);assert minimal([0,1,2],[0,3,4],[0,-1,-1,1,1],{0,1})==[0,3,2]
    dom=[(0,3),(4,5),(7,8)];refuse(validate_points,[2,3,7],dom,[-1]*8,set())
    assert validate_points([2,4,7],dom,[-1]*8,set())==set()
    refuse(same,{('x',1)},{('x',2)})
    refuse(loo,[(0,1,0),(1,0,0)],[0],2,0)
    print('PASS: cuts, conflict, required identities, reversal, reduced moves, synthetic negatives')
def valid_pair(ps):return validate_points(ps,[(0,2)],[0,0],{0})
def same(A,B):assert A==B
if __name__=='__main__':main()
