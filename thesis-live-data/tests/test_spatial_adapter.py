import numpy as np
import torch
from models.spatial_adapter import SpatialAdapter, aggregate_features, relations
from training.spatial import features_for_day


def test_identity_and_zero_initialization_preserve_quantiles():
    x = np.random.default_rng(0).normal(size=(2, 3, 8, 10)).astype('float32')
    inputs = aggregate_features(x, np.stack([np.eye(3, dtype='float32')]*3))
    for i in range(4):
        np.testing.assert_allclose(inputs[..., i*10:(i+1)*10], x)
    q = torch.randn(2, 9, 3, 8).sort(dim=1).values
    model = SpatialAdapter()
    scale = torch.ones(2, 3, 1)
    torch.testing.assert_close(model(inputs, q, scale), q)
    with torch.no_grad():
        model.network[-1].weight.fill_(.1)
    assert torch.all(torch.diff(model(inputs, q, scale), dim=1) >= 0)


def test_graph_neighbors_and_unknown_station_fallback():
    graph = dict(station_ids=np.array(['a','b','missing']), known=np.array([1,1,0],bool),
                 membership_r8=np.array([[1],[1],[0]],dtype='float32'))
    for r in (8,7,6):
        graph[f'adjacency_r{r}'] = np.array([[0,1,0],[1,0,0],[0,0,0]],dtype='float32')
    for variant in ('same_cell','local','multiscale','shuffled'):
        a=relations(graph,variant)
        np.testing.assert_allclose(a.sum(-1),1)
        np.testing.assert_equal(a[:,2],[[0,0,1]]*3)
    a=relations(graph,'local')
    x=np.array([[[[2.]],[[7.]],[[10.]]]],dtype='float32')
    result=aggregate_features(x,a)
    np.testing.assert_equal(result[0,:,0,1].numpy(),[7.,2.,10.])


def test_features_use_past_only_and_record_missingness():
    history=np.ones((14*8,3),dtype='float32')
    history[-8:,0]=np.nan
    q=np.ones((9,8,3),dtype='float32')
    x,scale=features_for_day(history,q,8)
    assert x.shape==(3,8,10) and scale.shape==(3,1)
    assert np.isfinite(x).all()
    np.testing.assert_allclose(x[0,:,7],13/14)
    np.testing.assert_allclose(x[1,:,7],1)
