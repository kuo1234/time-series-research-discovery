"""Aggregate seed-level scores and report the prespecified pilot gate."""
import argparse
from pathlib import Path
import pandas as pd
p=argparse.ArgumentParser()
p.add_argument('directory',type=Path);p.add_argument('out',type=Path)
args=p.parse_args()
tables=[]
for seed in range(7101,7106):
    t=pd.read_csv(args.directory/f'pilot_{seed}'/'metrics.csv')
    assert not t.arm.duplicated().any()
    t['seed']=seed
    tables.append(t)
rows=pd.concat(tables,ignore_index=True)
means=rows.groupby('arm')[['ap','auc','vus_pr','f1','fpr','alarms_per_1000_normal']].mean()
comparators=['numeric_contextual','numeric_joint_knn','numeric_concordance','reference_OEWK_fusion','candidate_b3_unmasked_context','candidate_b3_permuted_context']
diff=means.loc['candidate_b3_context','ap']-means.loc[comparators,'ap']
passed=bool((diff.iloc[:4]>=.02).all() and (diff.iloc[4:]>0).all())
args.out.mkdir(exist_ok=True)
means.to_csv(args.out/'synthetic_means.csv')
diff.to_csv(args.out/'paired_ap_contrasts.csv',header=['mean_difference'])
print('engineering sensitivity passes pilot contrasts:',passed)
