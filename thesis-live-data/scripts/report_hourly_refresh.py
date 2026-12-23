"""Report fixed daily versus hourly-refresh policies on shared labels."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from zoneinfo import ZoneInfo
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'outputs/hourly_refresh_20261105'
r=pd.read_csv(OUT/'metrics.csv');t=pd.read_csv(OUT/'latencies.csv')
models=['frozen_4m','h3_local','geographic_attention','tpatchgnn']
labels=['Toto 4M','Toto + H3 correction','Toto + geographic attention','t-PatchGNN']
summary=t.groupby('model').agg(median_model_s=('model_seconds','median'),median_total_s=('total_seconds','median'),p95_total_s=('total_seconds',lambda x:x.quantile(.95)),issues=('hour','count')).loc[models]
summary.to_csv(OUT/'speed_summary.csv')
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'})
def save(fig,name):
    fig.savefig(OUT/f'{name}.png',dpi=200);fig.savefig(OUT/f'{name}.svg');plt.close(fig)
fig,ax=plt.subplots(figsize=(10,4.5))
y=np.arange(4)
ax.barh(y,summary.median_total_s,color='#bacbdd',label='Including input preparation')
ax.barh(y,summary.median_model_s,color='#276bb0',label='Forecast computation*')
for i,v in enumerate(summary.median_total_s):ax.text(v+.01,i,f'{v:.3f} s',va='center')
ax.set_yticks(y,labels);ax.invert_yaxis();ax.set_xlim(0,summary.median_total_s.max()*1.25);ax.set_xlabel('Median seconds per 24-hour forecast for all 100 stations');ax.legend(frameon=False,loc='lower center',bbox_to_anchor=(.5,1.01),ncol=2,fontsize=9)
fig.suptitle('Inference speed · CPU, 4 threads',fontsize=16);fig.subplots_adjust(left=.3,right=.97,bottom=.23,top=.80)
fig.text(.04,.03,'504 hourly calls per model; model loading excluded. Full 14-day context is recomputed each time.\n*H3 includes correction-feature preparation and the correction network. t-PatchGNN is a point model.',fontsize=9)
save(fig,'inference_speed')
fig,axes=plt.subplots(1,2,figsize=(12,5))
for ax,metric,title in zip(axes,['mae_macro','wql_pooled'],['MAE (bikes) ↓','WQL ↓']):
    for offset,policy,color in [(-.19,'daily','#8c959f'),(.19,'hourly','#197c68')]:
        vals=[r[(r.model==m)&(r.policy==policy)][metric].iloc[0] for m in models]
        ax.bar(np.arange(4)+offset,vals,width=.36,color=color,label='Once daily' if policy=='daily' else 'Refreshed hourly')
        for i,v in enumerate(vals):
            if np.isfinite(v):ax.text(i+offset,v,f'{v:.3f}',ha='center',va='bottom',fontsize=9)
    ax.set_xticks(np.arange(4),['Toto 4M','+ H3','+ geographic\nattention','t-PatchGNN']);ax.set_ylabel(title);ax.set_ylim(0,ax.get_ylim()[1]*1.25);ax.set_xlim(-.6,3.6);ax.legend(frameon=False,fontsize=9,loc='upper left')
axes[1].text(3,.02,'Point model:\nWQL not reported',ha='center',fontsize=9)
fig.suptitle('Does refreshing forecasts every hour help?',fontsize=17)
fig.subplots_adjust(left=.07,right=.98,bottom=.24,top=.87,wspace=.22)
fig.text(.05,.03,'Same observed timestamps: 100 stations, Oct 6–26, 2025. Hourly policy uses only the first hour of each new 24h forecast.\nThis compares forecast ages (5–60 min vs 5 min–24h), not equal-lead predictive skill. Existing seed-0 models; no retraining.',fontsize=9)
save(fig,'daily_vs_hourly_metrics')

with np.load(OUT/'frozen_4m.npz') as d:
    daily,hourly,truth,ids,starts=[d[k] for k in ['daily','hourly','truth','station_ids','target_start']]
with np.load(OUT/'geographic_attention.npz') as d:geo=d['hourly']
cases=pd.read_csv(ROOT/'outputs/supervisor_meeting_20261105/10_worst_station_days.csv',dtype={'station_id':str}).head(4)
fig,axes=plt.subplots(2,2,figsize=(13,7))
for ax,c in zip(axes.flat,cases.itertuples()):
    timestamp=int(pd.Timestamp(c.date,tz='America/Toronto').timestamp());day=int(np.flatnonzero(starts==timestamp)[0]);j=int(np.flatnonzero(ids==c.station_id)[0]);dates=pd.to_datetime(timestamp+np.arange(288)*300,unit='s',utc=True).tz_convert('America/Toronto')
    ax.plot(dates,truth[day,:,j],'.-',color='#333',markersize=3,lw=.7,label='Observed')
    ax.plot(dates,np.maximum(daily[day,4,:,j],0),color='#c46c45',lw=1.3,label='Toto, once daily')
    ax.plot(dates,np.maximum(hourly[day,4,:,j],0),color='#276bb0',lw=1.4,label='Toto, hourly refresh')
    ax.plot(dates,np.maximum(geo[day,4,:,j],0),color='#168267',lw=1,ls='--',label='Geographic attention, hourly')
    ax.set_title(f'Station {c.station_id} · {c.date}');ax.set_ylim(bottom=0);ax.set_ylabel('Available bikes');ax.grid(alpha=.15)
    ax.xaxis.set_major_locator(mdates.HourLocator(byhour=[0,6,12,18],tz=ZoneInfo('America/Toronto')));ax.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M',tz=ZoneInfo('America/Toronto')))
    ax.set_xlim(dates[0],dates[-1])
fig.suptitle('Previously selected daily-forecast failures, with hourly refresh',fontsize=16,y=.98)
fig.legend(*axes[0,0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,.94),ncol=4,frameon=False,fontsize=10)
fig.tight_layout(rect=[0,.07,1,.87]);fig.text(.04,.02,'Cases selected by daily-model error before the hourly run. Toronto time. Lines join forecasts issued at successive hours.\nUpdates use only observations before each hour; sudden changes remain unknown until observed.',fontsize=9)
save(fig,'hourly_forecast_examples')

# Paired day-block uncertainty for MAE differences; station-macro metric.
rng=np.random.default_rng(1729);n=len(starts)
indices=((rng.integers(n,size=(1000,7))[:,:,None]+np.arange(3))%n).reshape(1000,-1)[:,:n]
intervals=[]
for model in models:
    with np.load(OUT/f'{model}.npz') as d:
        obs=d['truth'];a=d['daily'];b=d['hourly'];a=a if a.ndim==3 else a[:,4];b=b if b.ndim==3 else b[:,4]
        ea=np.nansum(abs(obs-a.clip(0)),axis=1);eb=np.nansum(abs(obs-b.clip(0)),axis=1);count=np.isfinite(obs).sum(1)
    def delta(ix):
        c=count[ix].sum(0);e=(eb[ix]-ea[ix]).sum(0)
        return np.nanmean(np.divide(e,c,out=np.full_like(e,np.nan),where=c>0))
    draws=[delta(ix) for ix in indices];lo,hi=np.quantile(draws,[.025,.975])
    intervals.append(dict(model=model,hourly_minus_daily_mae=delta(np.arange(n)),low=lo,high=hi))
pd.DataFrame(intervals).to_csv(OUT/'paired_day_intervals.csv',index=False)
lines=['# Hourly refresh experiment','','Same 14-day context duration, refreshed every hour. Each call predicts 24 hours; only its first hour is used for the refreshed-policy evaluation. No parameter updates. All four variants use the existing seed-0 checkpoints.','',
'| Model | Daily MAE | Hourly MAE | Reduction | Median total seconds |','|---|---:|---:|---:|---:|']
for m,label in zip(models,labels):
    a=r[(r.model==m)&(r.policy=='daily')].iloc[0];b=r[(r.model==m)&(r.policy=='hourly')].iloc[0]
    lines.append(f'| {label} | {a.mae_macro:.4f} | {b.mae_macro:.4f} | {(1-b.mae_macro/a.mae_macro)*100:.1f}% | {summary.loc[m,"median_total_s"]:.3f} |')
lines += ['','## Interpretation','',
'This is an operational freshness comparison, not an equal-horizon comparison. Daily forecasts are evaluated at leads up to 24 hours; hourly forecasts at leads up to one hour. Do not claim that 24-hour-ahead accuracy improved by the percentage above. Missing labels remain masked and MASE uses identical daily historical denominators. Every hourly call recomputes a full 24-hour forecast; this costs 24 times as many calls per day.',
'','The current-coordinate graph proxy and previously inspected test remain exploratory limitations. The adapters were trained on daily midnight windows, so hourly issuance introduces a deployment change. t-PatchGNN remains the initial limited-budget checkpoint, not a fully tuned architecture benchmark. Geographic attention and H3 models use the same station ordering as their checkpoints. H3 clock features are aligned to local time at each hourly origin.',
'','## Verification','',
'Each model’s recomputed midnight predictions matched its original saved daily predictions within float32 tolerance. The original future labels were checked against the panel. No future samples enter input filling or normalization. Paired MAE intervals resample circular three-day blocks (1,000 draws); one checkpoint seed per method, not training-seed uncertainty.','']
(OUT/'RESULTS.md').write_text('\n'.join(lines))
print(r.to_string(index=False));print(summary.to_string());print(pd.DataFrame(intervals).to_string(index=False))
