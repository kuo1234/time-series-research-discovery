from pipeline import *
for k in ['u0001','u0002','u0057','u0351','u0823']:
 with np.load('private/inputs/'+k+'.npz') as f:z=dict(f)
 s,b=simulate(k,z);print(k,len(s),len(b['boxes']),len(b['boxes']['M2','Bi','0.1']),len(b['outside']['methods']))
