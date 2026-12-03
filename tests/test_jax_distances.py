"""Geographic distances under JIT and covariance-parameter differentiation."""
import numpy as np
import pytest
jax = pytest.importorskip('jax')
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
from pyproj import Geod
from VarioCorreKrigE.jax_models import pairwise_distances, geodesic_pairwise


def test_ellipsoidal_distance_under_jit():
    X = np.array([[-43.53,172.63],[-43.60,172.70],[-43.50,172.45]])
    lon1,lon2=np.broadcast_arrays(X[:,1,None],X[None,:,1]);lat1,lat2=np.broadcast_arrays(X[:,0,None],X[None,:,0])
    _,_,expected=Geod(ellps='WGS84').inv(lon1,lat1,lon2,lat2)
    expected/=1000
    for fn in [lambda x:pairwise_distances(x,distance_type='geographic',chunk_cols=2),
               jax.jit(lambda x:pairwise_distances(x,distance_type='geographic',chunk_cols=2))]:
        np.testing.assert_allclose(fn(X),expected,atol=1e-10)
    def objective(r,x):
        d=pairwise_distances(x,distance_type='geographic')
        return jnp.exp(-3*d/r).sum()
    val,grad=jax.jit(jax.value_and_grad(objective))(12.,X)
    np.testing.assert_allclose(val,np.exp(-3*expected/12).sum())
    np.testing.assert_allclose(grad,(np.exp(-3*expected/12)*3*expected/12**2).sum())
    out=jax.jit(jax.vmap(lambda x:pairwise_distances(x,distance_type='geographic')))(np.stack([X,X]))
    np.testing.assert_allclose(out,np.stack([expected,expected]))


def test_angular_wrapping():
    a=np.array([0.,360.,1e-8,180.,-90.]);d=np.abs(np.mod(a,360)[:,None]-np.mod(a,360)[None,:])
    np.testing.assert_allclose(jax.jit(lambda x:pairwise_distances(x,distance_type='angular'))(a),np.minimum(d,360-d),atol=1e-12)

@pytest.mark.parametrize('name,fn,extra', [
    ('exponential', 'rhoExp', ()), ('gaussian', 'rhoGau', ()),
    ('spherical', 'rhoSph', ()), ('cubic', 'rhoCub', ()),
    ('powered_exponential', 'rhoPxp', (1.3,)),
])
def test_jax_kernel_matches_numpy(name, fn, extra):
    from VarioCorreKrigE import jax_models as jm
    from VarioCorreKrigE.correfit import CORRELATION_MODELS
    x = np.array([[0., 0.], [1., 2.], [4., 1.], [9., 7.]])
    d = np.linalg.norm(x[:, None] - x[None, :], axis=-1)
    expected = CORRELATION_MODELS[name](d, 8., *extra, alpha=1.)
    actual = getattr(jm, fn)(x, 8., *extra, distance_type='euclidean', nugget=0.)
    np.testing.assert_allclose(actual, expected, atol=1e-12)


def test_powered_exponential_gradient_at_zero_distance():
    from VarioCorreKrigE.jax_models import rhoPxp
    x = jnp.array([[0., 0.], [0., 0.], [1., 2.]])
    val, gradient = jax.jit(jax.value_and_grad(
        lambda beta: rhoPxp(x, 8., beta, 'euclidean').sum()))(1.2)
    assert np.isfinite(val) and np.isfinite(gradient)


def test_duplicate_block_ids_rejected():
    from VarioCorreKrigE.jax_models import _normalize_train_data
    x = np.array([[0., 0.], [1., 2.]])
    with pytest.raises(ValueError, match='unique block IDs'):
        _normalize_train_data(dict(X=[x, x], z=[np.ones(2), np.ones(2)], idx=['a','a']))
