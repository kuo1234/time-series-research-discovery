"""One flock token per reserved worker, released even on process termination."""
import fcntl,os,sys,time,pathlib
n,maximum=map(int,sys.argv[1:3]); assert 0<n<=maximum<=min(24,os.cpu_count())
root=pathlib.Path('private/slots');root.mkdir(exist_ok=True);t=time.time()
while True:
 handles=[]
 with (root/'registry').open('a') as guard:
  fcntl.flock(guard,fcntl.LOCK_EX)
  for i in range(maximum):
   f=(root/str(i)).open('a')
   try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
   except BlockingIOError:f.close();continue
   handles.append(f);os.set_inheritable(f.fileno(),True)
   if len(handles)==n:break
  if len(handles)<n:
   for f in handles:f.close()
 if len(handles)==n:break
 time.sleep(5)
print('ADMITTED',n,maximum,'queued',t,'start',time.time(),flush=True)
os.execvp(sys.argv[3],sys.argv[3:])
