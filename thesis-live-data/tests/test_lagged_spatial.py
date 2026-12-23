import numpy as np
from models.lagged_spatial import lag_bank, local_matrix, design


def test_lags_are_exact_and_future_cannot_change_features():
    values=np.arange(60,dtype='float32').reshape(30,2)
    bank=lag_bank(values,20,np.ones(2),context=20)
    for i,lag in enumerate([0,1,3,6,12]):
        np.testing.assert_equal(bank[:,3*i],values[20-lag])
        np.testing.assert_equal(bank[:,3*i+1],2)
    values[21:]=99999
    np.testing.assert_equal(bank,lag_bank(values,20,np.ones(2),context=20))
    values[20,0]=np.nan
    assert lag_bank(values,20,np.ones(2),context=20)[0,2]==0


def test_messages_match_neighbors_and_controls():
    graph={'adjacency_r8':np.array([[0,1,0],[1,0,0],[0,0,0]]),'known':np.array([1,1,0],bool)}
    a=local_matrix(graph)
    np.testing.assert_equal(a,[[0,1,0],[1,0,0],[0,0,1]])
    bank=np.arange(45,dtype='float32').reshape(1,3,15)
    cache={'features':np.zeros((1,3,4,10),dtype='float32')}
    for variant in ['nonspatial','geographic','geographic_lagged','shuffled','shuffled_lagged']:
        assert design(cache,bank,graph,variant).shape==(1,3,4,40)
    x=design(cache,bank,graph,'geographic_lagged').numpy()
    np.testing.assert_equal(x[0,0,0,25:],bank[0,1])
    np.testing.assert_equal(x[0,2,0,25:],bank[0,2])
    x=design(cache,bank,graph,'geographic').numpy()
    np.testing.assert_equal(x[0,0,0,25:],np.tile(bank[0,1,:3],5))
    x=design(cache,bank,graph,'nonspatial').numpy()
    np.testing.assert_equal(x[0,0,0,25:],bank[0,0])


def test_shuffle_preserves_graph_degrees_and_isolated_unknowns():
    a=np.zeros((8,8),dtype='float32')
    a[0,1:4]=1;a[1:4,0]=1;a[4,5]=a[5,4]=1
    graph={'adjacency_r8':a,'known':np.array([1]*7+[0],bool)}
    real,shuffled=local_matrix(graph),local_matrix(graph,True)
    assert not np.array_equal(real,shuffled)
    np.testing.assert_allclose(shuffled.sum(1),1)
    np.testing.assert_equal(shuffled[7],real[7])
    np.testing.assert_equal(np.sort((real>0).sum(1)),np.sort((shuffled>0).sum(1)))
