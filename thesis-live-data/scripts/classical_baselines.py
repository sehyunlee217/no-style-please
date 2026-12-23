"""Daily 24h statistical baselines; identical 14-day contexts and observed labels to Toto."""
from pathlib import Path
import sys,time,json,warnings
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor
from statsforecast.models import AutoETS,ARIMA
ROOT=Path('/Users/seunghyunlee/Desktop/thesis-live-data');sys.path.insert(0,str(ROOT))
from forecasting.rolling import fill_context
OUT=ROOT/'outputs/classical_baselines_20261105'
def fit(y):
    predictions=[];seconds=[]
    for name in ['ETS','ARIMA']:
        t=time.perf_counter()
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            if name=='ETS':q=AutoETS(season_length=288,model='ANA').forecast(y=y,h=288)['mean']
            else:
                # SARIMA(1,0,0)(0,1,0)[288], fitted by conditional sum of squares.
                delta=y[288:]-y[:-288]
                den=float(delta[:-1] @ delta[:-1])
                phi=float(np.clip((delta[1:] @ delta[:-1])/den,-.999999,.999999)) if den>0 else 0.0
                q=y[-288:]+phi**np.arange(1,289)*delta[-1]
        predictions.append(q);seconds.append(time.perf_counter()-t)
    return np.stack(predictions),seconds

def main():
    OUT.mkdir(exist_ok=False)
    p=np.load(ROOT/'storage/processed/2025-09-22_2025-10-27_5min_100stations/panel.npz')
    ref=np.load(ROOT/'outputs/toto_100_stations_20261104/toto/forecasts.npz');origins=ref['origins']
    values=p['values'];truth=values[origins[:,None]+np.arange(1,289)]
    forecasts={k:[] for k in ['Persistence','Seasonal naive (daily)','Seasonal naive (weekly)','ETS (A,N,A)','SARIMA (1,0,0)(0,1,0)']};scales=[];timings=[]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for d,o in enumerate(origins):
            history=values[o-4031:o+1];x=fill_context(history).astype(float)
            diff=abs(history[288:]-history[:-288]);scales.append(np.nanmean(diff,axis=0))
            forecasts['Persistence'].append(np.repeat(x[-1:],288,axis=0))
            forecasts['Seasonal naive (daily)'].append(x[-288:])
            forecasts['Seasonal naive (weekly)'].append(x[-2016:-1728])
            t=time.perf_counter();r=list(pool.map(fit,[x[:,j] for j in range(100)],chunksize=1))
            for k,name in enumerate(['ETS (A,N,A)','SARIMA (1,0,0)(0,1,0)']):forecasts[name].append(np.stack([a[0][k] for a in r],axis=1))
            timings.append(dict(day=d,combined_wall_seconds=time.perf_counter()-t,ets_fit_predict_sum_s=sum(a[1][0] for a in r),arima_fit_predict_sum_s=sum(a[1][1] for a in r)))
            print(f'{d+1}/21 days complete ({timings[-1]["combined_wall_seconds"]:.1f}s)',flush=True)
    forecasts={k:np.stack(v) for k,v in forecasts.items()}
    for size,folder in [('4M','toto'),('22M','toto_22m'),('313M','toto_313m')]:
        f=np.load(ROOT/f'outputs/toto_100_stations_20261104/{folder}/forecasts.npz');np.testing.assert_array_equal(origins,f['origins']);forecasts[f'Toto {size}']=f['quantiles'][:,4]
    rows=[];scale=np.stack(scales)[:,None,:]
    for name,q in forecasts.items():
        assert q.shape==truth.shape and np.isfinite(q).all()
        e=abs(truth-np.maximum(q,0));rows.append(dict(model=name,mae=float(np.nanmean(np.nanmean(e,axis=(0,1)))),mase=float(np.nanmean(e/scale)),labels=int(np.isfinite(truth).sum())))
    df=pd.DataFrame(rows);df.to_csv(OUT/'metrics.csv',index=False);pd.DataFrame(timings).to_csv(OUT/'timings.csv',index=False)
    np.savez_compressed(OUT/'forecasts.npz',**forecasts,truth=truth,station_ids=p['station_ids'],origins=origins)
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(10,5));s=df.sort_values('mae');ax.barh(s.model,s.mae,color=['#267da3' if 'Toto' in n else '#888888' for n in s.model]);ax.invert_yaxis()
    for i,v in enumerate(s.mae):ax.text(v+.03,i,f'{v:.3f}',va='center')
    ax.set_xlim(0,s.mae.max()*1.15);ax.set_xlabel('MAE (available bikes); lower is better');ax.set_title('Statistical baselines versus pretrained Toto\n100 stations · Oct 6–26, 2025 · daily 24-hour forecasts');fig.tight_layout();fig.savefig(OUT/'comparison.png',dpi=180)
    (OUT/'README.md').write_text('14-day context; 21 daily 24h forecasts; 100 stations. All inputs causally forward-filled, leading gaps zero; only observed targets scored. All predictions clipped at zero. ETS(A,N,A): additive error, no trend, daily additive seasonality. SARIMA(1,0,0)(0,1,0)[288]: daily differencing followed by zero-mean AR(1), CSS estimation, seasonal integration. Fixed specifications, no test-set tuning. Daily and weekly seasonal naive included. MASE uses daily seasonal differences on unfilled context. Point metrics only: no artificial predictive distributions for baselines. Statistical timing includes fitting anew; not comparable to pretrained inference alone.\n')
    print(df.to_string(index=False),flush=True)
if __name__=='__main__':main()
