"""Summarize matched adapters and paired circular day-block uncertainty."""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root=Path(sys.argv[1])
results=pd.read_csv(root/'results.csv')
variants=list(results.variant.unique())
labels=['Frozen 4M','Nonspatial','Geographic','Geographic + lags','Shuffled','Shuffled + lags']
summary=results.groupby('variant',sort=False).agg(mae=('mae_macro','mean'),mae_sd=('mae_macro','std'),
    mase=('mase_pooled','mean'),wql=('wql_pooled','mean'),wql_sd=('wql_pooled','std'))
early=pd.read_csv(root/'first_hour.csv').groupby('variant',sort=False).agg(first_hour_mae=('mae_macro','mean'),first_hour_wql=('wql_pooled','mean'))
summary=summary.join(early);summary.to_csv(root/'summary.csv')
ref=dict(np.load(root/'test_reference.npz'));truth=ref['truth'];valid=np.isfinite(truth)
errors={};losses={};station_rows=[]
for variant in variants:
    paths=sorted(root.glob(f'{variant}_seed*/test_forecasts.npz'))
    forecasts=[np.load(p)['quantiles'] for p in paths] if paths else [ref['quantiles']]
    ae=[];ql=[]
    for q in forecasts:
        q=np.maximum(q,0)
        error=truth[:,None]-q
        levels=np.arange(1,10)[None,:,None,None]/10
        ae.append(np.abs(truth-q[:,4]));ql.append(2*np.maximum(levels*error,(levels-1)*error).mean(1))
    errors[variant]=np.mean(ae,axis=0);losses[variant]=np.mean(ql,axis=0)
    perstation=np.nanmean(errors[variant],axis=(0,2))
    for sid,score in zip(ref['station_ids'],perstation):
        station_rows.append(dict(variant=variant,station_id=sid,mae=score))
pd.DataFrame(station_rows).to_csv(root/'station_metrics.csv',index=False)
rng=np.random.default_rng(1729);n=len(truth)
indices=((rng.integers(n,size=(1000,(n+2)//3))[:,:,None]+np.arange(3))%n).reshape(1000,-1)[:,:n]
# Aggregate counts/sums first; avoid treating stations and adjacent samples as independent.
count=valid.sum(2);mass=np.nansum(np.abs(truth),axis=(1,2))
error_sums={v:np.nansum(errors[v],axis=2) for v in variants}
loss_sums={v:np.nansum(losses[v],axis=(1,2)) for v in variants}
def scores(variant,ix):
    e=error_sums[variant][ix].sum(0)
    c=count[ix].sum(0)
    mae=np.nanmean(np.divide(e,c,out=np.full_like(e,np.nan),where=c>0))
    wql=loss_sums[variant][ix].sum()/mass[ix].sum()
    return np.array([mae,wql])
pairs=[('nonspatial','frozen_4m'),('geographic','nonspatial'),('geographic_lagged','geographic'),
       ('geographic_lagged','nonspatial'),('geographic','shuffled'),('geographic_lagged','shuffled_lagged')]
intervals=[]
for a,b in pairs:
    point=scores(a,np.arange(n))-scores(b,np.arange(n))
    draws=np.array([scores(a,ix)-scores(b,ix) for ix in indices])
    for j,metric in enumerate(['mae','wql']):
        lo,hi=np.quantile(draws[:,j],[.025,.975])
        intervals.append(dict(comparison=f'{a} minus {b}',metric=metric,difference=point[j],low=lo,high=hi))
pd.DataFrame(intervals).to_csv(root/'paired_day_intervals.csv',index=False)
fig,axes=plt.subplots(1,3,figsize=(13,4.6))
colors=['#737d85','#4480b5','#30957a','#15634d','#c29b73','#af7750']
for ax,(metric,title) in zip(axes,[('mae','Day-ahead MAE'),('wql','Day-ahead WQL'),('first_hour_mae','First-hour MAE')]):
    vals=summary.loc[variants,metric].to_numpy()
    ax.barh(labels,vals,color=colors);ax.invert_yaxis();ax.set_title(title);ax.set_xlim(0,max(vals)*1.2)
    for i,v in enumerate(vals):ax.text(v+max(vals)*.015,i,f'{v:.4f}',va='center',fontsize=9)
    ax.spines[['top','right']].set_visible(False)
fig.suptitle('Frozen Toto 4M + matched spatial corrections · 100 stations',fontsize=13)
fig.text(.5,.015,'Three training seeds; daily 24h forecasts; first hour is a subset of those forecasts. Lower is better.',ha='center',fontsize=9)
fig.tight_layout(rect=[0,.05,1,.94]);fig.savefig(root/'comparison.png',dpi=170);plt.close(fig)
lines=['# Matched geographic lag correction experiment','',
'Frozen Toto 4M; 100 stations; 14 days of context; 24-hour forecasts issued daily for October 6–26, 2025.',
'Train July 1–August 31 (62 days), validate September 1–14 (14 days). Every arm has 1,857 trainable parameters, 300 updates, batch 4, identical optimizer and three seeds. Validation WQL alone selects the checkpoint, including the unchanged baseline at step zero.','',
'## Results','', '| Method | MAE | MASE | WQL | First-hour MAE |','|---|---:|---:|---:|---:|']
for name,label in zip(variants,labels):
    r=summary.loc[name];lines.append(f'| {label} | {r.mae:.4f} | {r.mase:.4f} | {r.wql:.4f} | {r.first_hour_mae:.4f} |')
lines += ['', '## Interpretation and controls','',
'Every arm receives the same 10 frozen-forecast/calendar features and the station’s own 15 lag features. Nonspatial duplicates only its own lag bank. Geographic uses the mean of neighbors’ issue-time features repeated across five slots; lagged geographic uses their lag-specific features. Identical input width matches nominal parameter counts, not information content. H3 r8 same/adjacent cells define neighbors; self edges are excluded except for isolated/unknown fallback. Shuffled variants permute known station locations using one fixed permutation (1729); three training seeds do not represent three graph randomizations.',
'', 'Each lag contributes a normalized bike level, preceding five-minute change and a two-observation validity flag. Lags are 0, 5, 15, 30, 60 minutes before issue. Missing inputs are filled only from earlier history; labels remain masked. No observation after the issue time enters these features. This is a mean-neighbor residual model, not a learned travel-time or directed trip-flow model.',
'', 'Paired intervals in paired_day_intervals.csv use 1,000 circular three-day block resamples, averaging errors across seeds; negative differences favor the first method. These exploratory intervals quantify day variation, not all model-selection, graph or seasonal uncertainty.',
'', '## Limits','',
'The test period was previously inspected and the cohort was selected retrospectively. Geography uses current coordinates: 95/100 stations mapped, five fall back to self. Two evaluation stations have no training observations. This is exploratory evidence; confirm on new dates and historically verified locations.',
'First-hour scores are the first 12 steps of midnight-issued day-ahead forecasts, not rolling intraday forecasts. Do not infer that minute-scale departures improve forecasts throughout the next day. A separate intraday rolling experiment is required to directly evaluate that hypothesis.',
'WQL and MAE use nonnegative-clipped forecasts consistently with the existing evaluator; the saved forecasts retain raw corrections. The adapter shifts all quantiles together, so this pilot cannot learn new uncertainty widths.',
'', '## Reproduce','', '```sh',
'python scripts/train_lagged_spatial.py spatial_training.allow_current_location_proxy=true',
'python scripts/report_lagged_spatial.py /absolute/path/to/output','```','']
(root/'RESULTS.md').write_text('\n'.join(lines))
print(summary.to_string())
print(pd.DataFrame(intervals).to_string(index=False))
