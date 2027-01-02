from lib import *
import secrets,csv,shutil
r=P(sys.argv[2]);assert sha(r/'curves.sha256')=='9780d10fe3cadb30081bacf3fbd79158e1b17209e9e48f3a7803dd315f90229d' and sha(r/'roster.csv')=='1f39444b0050ac00c3b097f068063c02d83c0079d53375dcc010ac2019dffee8'
rows=list(csv.DictReader((r/'roster.csv').open()));assert len(rows)==350;secrets.SystemRandom().shuffle(rows)
curves={s[66:]:s[:64] for s in (r/'curves.sha256').read_text().splitlines()};assert len(curves)==350
P('blind').mkdir();P('pred').mkdir();info={}
for i,row in enumerate(rows):
 k='b%04d'%i;f=row['file']+'.npz';assert P(f).name==f and f in curves
 jobs[k]={};dest=P('blind')/k;dest.mkdir()
 for tag in (['480'] if int(row['T'])>=2640 else [])+['240','60','tta']:
  src=r/('tta/240' if tag=='tta' else 'maps/'+tag)/f;dst=dest/(tag+'.npz');shutil.copyfile(src,dst);jobs[k][tag]=sha(dst)
 info[k]=dict(file=f,ds=row['ds'],overlap=int(row['overlap']),curve=curves[f],label=sha(r/'out/y'/f))
write('jobs.json',jobs);write('private.json',info);write('prepared.json',dict(jobs=sha('jobs.json'),private=sha('private.json'),pin=sys.argv[1],time=time.time()));print('PREP',len(info))
