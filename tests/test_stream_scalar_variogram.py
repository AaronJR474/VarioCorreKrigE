import numpy as np
import pytest
from VarioCorreKrigE.variofit import _stream_scalar_matheron, _build_pair_arrays, _binned_semivariogram_from_pairs, variofit

@pytest.mark.parametrize('mode',['cartesian','geographic','angular'])
@pytest.mark.parametrize('cap',[None,4])
def test_stream_matches_pair_array(mode,cap):
    rng=np.random.default_rng(6); X=rng.uniform(0,8,(38,2)); y=rng.normal(size=38);y[3]=np.nan
    if mode=='geographic': X=X*.03+[-43.,172.];limit=25.;width=5.
    elif mode=='angular': X=X[:,0]*45.;limit=100.;width=20.
    else:limit=6.;width=1.5
    d,dz=_build_pair_arrays(y,X,mode,limit,width,max_neighbors=cap,query_chunk_size=5)
    ref=_binned_semivariogram_from_pairs(d,dz,width,limit,'Matheron',None)
    for chunk in [1,7,19]:
        out=_stream_scalar_matheron(y,X,mode,limit,width,max_neighbors=cap,query_chunk_size=chunk)
        for a,b in zip(out,ref): np.testing.assert_allclose(a,b,rtol=1e-13,atol=1e-13,equal_nan=True)
