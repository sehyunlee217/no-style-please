from types import SimpleNamespace
import numpy as np
import torch
from torch import nn
from models.geographic_attention import GeographicAttention, relative_geography
from models.tpatchgnn import patch_history


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.config=SimpleNamespace(num_heads=2)
        self.last_mask=None

    def forward(self,state,seq_ids=None,**kwargs):
        self.last_mask=kwargs.get('attn_mask')
        q=state[:,None].expand(-1,2,-1,-1)
        return torch.nn.functional.scaled_dot_product_attention(q,q,q,attn_mask=self.last_mask).mean(1)


def test_zero_bias_gradients_and_original_masks():
    coordinates=np.array([[43.65,-79.38],[43.66,-79.37],[np.nan,np.nan]])
    features,valid=relative_geography(coordinates)
    base=Attention();wrapper=GeographicAttention(base,features,valid)
    x=torch.randn(2,3,4)
    mask=torch.zeros(1,1,3,3);mask[...,0,1]=-torch.inf
    expected=base(x,attn_mask=mask)
    result=wrapper(x,attn_mask=mask)
    torch.testing.assert_close(expected,result)
    result.square().sum().backward()
    assert wrapper.bias[-1].weight.grad.abs().sum()>0
    assert torch.isneginf(base.last_mask[...,0,1]).all()
    with torch.no_grad(): wrapper.bias[-1].bias.fill_(2)
    wrapper(x,attn_mask=mask)
    assert torch.all(base.last_mask[...,2,:]==0)
    assert torch.all(base.last_mask[...,:,2]==0)
    np.testing.assert_allclose(features[0,1,:2],-features[1,0,:2])


def test_tpatch_packing_preserves_values_times_and_unknowns():
    history=np.full((4032,2),np.nan,dtype='float32')
    history[[0,3,72,4000],0]=[1,2,3,4]
    x,t,mask,mean,scale=patch_history(history,72)
    assert mask.sum()==4 and not mask[:,:,1].any()
    np.testing.assert_allclose(x[:,:,0][mask[:,:,0].astype(bool)]*scale[0]+mean[0],[1,2,3,4],atol=1e-6)
    np.testing.assert_allclose(t[:,:,0][mask[:,:,0].astype(bool)],np.array([0,3,72,4000])/4319)
    assert np.isfinite(x).all() and np.isfinite(t).all()
