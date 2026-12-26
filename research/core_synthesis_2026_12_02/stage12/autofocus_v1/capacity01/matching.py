"""Matching kernel, with event list and witness passed explicitly instead of globals."""
from collections import defaultdict
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
def solve(name,edges,ev,witness,required=()):
 # Seed with required events; ordinary augmentations retain every saturated event.
 graph=defaultdict(list)
 for i,e in enumerate(edges):
  for j in e:graph[j].append(i)
 mat={}
 def add(j,seen):
  for i in graph[j]:
   if i in seen:continue
   seen.add(i)
   if i not in mat or add(mat[i],seen):mat[i]=j;return True
  return False
 for j in sorted(required):assert add(j,set())
 for j in sorted(set(graph)-set(required)):add(j,set())
 assert set(required)<=set(mat.values()) and len(mat)==len(set(mat.values())) and all(j in edges[i] for i,j in mat.items())
 if graph:
  ij=[(i,j) for i,es in enumerate(edges) for j in es];a,b=zip(*ij)
  adj=csr_matrix((np.ones(len(ij)),(a,b)),shape=(len(edges),len(ev)))
  assert np.count_nonzero(maximum_bipartite_matching(adj,perm_type='column')>=0)==len(mat)
 witness[name]=mat;return len(mat)-len(required)
