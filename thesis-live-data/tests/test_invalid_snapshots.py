"""An archived API error is missing data, not a valid or stale observation."""
import io
import json
import tarfile
import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from data.prepare import prepare_panel


def test_error_response_clears_earlier_reading_in_same_bin(tmp_path):
    folder=tmp_path/'archive/station_status'
    folder.mkdir(parents=True)
    start=int(pd.Timestamp('2025-03-18',tz='America/Toronto').timestamp())
    def save(offset, payload):
        raw=json.dumps(payload).encode()
        with tarfile.open(folder/f'{start+offset}.tar.xz','w:xz') as archive:
            member=tarfile.TarInfo('status.json');member.size=len(raw)
            archive.addfile(member,io.BytesIO(raw))
    def station(offset,count):
        return {'data':{'stations':[dict(station_id='A',num_bikes_available=count,
            last_reported=start+offset,is_installed=1,is_renting=1)]}}
    save(60,station(60,3))
    save(120,{'violations':[{'message':'Unexpected exception'}]})
    save(310,station(310,5))
    cfg=OmegaConf.create(dict(start='2025-03-18',end='2025-03-20',timezone='America/Toronto',
        frequency='5min',selection_days=1,archive=str(folder.parent),station_count=1,
        station_ids=['A'],min_coverage=0.,min_std=0.,max_age_minutes=10,panel=str(tmp_path/'panel.npz')))
    path=prepare_panel(cfg)
    with np.load(path) as data:
        assert np.isnan(data['values'][1,0])
        assert data['values'][2,0]==5
    meta=json.loads(path.with_suffix('.json').read_text())
    assert meta['rejected_snapshot_files']==[f'{start+120}.tar.xz']


def test_explicit_empty_station_has_no_fabricated_labels(tmp_path):
    import pytest
    folder = tmp_path / 'archive/station_status'
    folder.mkdir(parents=True)
    start = int(pd.Timestamp('2025-07-01', tz='America/Toronto').timestamp())
    payload = {'data': {'stations': [dict(station_id='A', num_bikes_available=3,
        last_reported=start+60, is_installed=1, is_renting=1)]}}
    raw = json.dumps(payload).encode()
    with tarfile.open(folder / f'{start+60}.tar.xz', 'w:xz') as archive:
        member = tarfile.TarInfo('status.json'); member.size = len(raw)
        archive.addfile(member, io.BytesIO(raw))
    cfg = OmegaConf.create(dict(start='2025-07-01', end='2025-07-03', timezone='America/Toronto',
        frequency='5min', selection_days=1, archive=str(folder.parent), station_count=2,
        station_ids=['B', 'A'], min_coverage=0., min_std=0., max_age_minutes=10,
        panel=str(tmp_path/'panel.npz')))
    with pytest.raises(ValueError, match='absent from archive'):
        prepare_panel(cfg)
    cfg.allow_empty_stations = True
    path = prepare_panel(cfg)
    with np.load(path) as panel:
        assert panel['station_ids'].tolist() == ['B', 'A']
        assert np.isnan(panel['values'][:, 0]).all()
        assert panel['values'][1, 1] == 3
    assert json.loads(path.with_suffix('.json').read_text())['unobserved_station_ids'] == ['B']
