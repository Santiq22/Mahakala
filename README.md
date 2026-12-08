
# Mahakala

Copyright (C) 2024 Aniket Sharma, Lia Medeiros, George N. Wong, CK Chan, et al.

Mahakala is a python + jax based implementation of a radiative ray-tracing algorithm for arbitrary spacetimes. See https://arxiv.org/abs/2304.03804 for more detail.

## Custom metrics

The default geodesic functions continue to use the Kerr metric. A custom
JAX-differentiable metric can instead be supplied with the signature
`metric_fn(position, parameters)`, returning a symmetric covariant `4 x 4`
tensor in asymptotically Cartesian coordinates ordered `(t, x, y, z)`. The
coordinate basis and affine step must use the same geometric length unit.
Mahakala's camera and geodesic state use the `(-+++)` signature.

JAX's default 32-bit precision is retained. Applications that need 64-bit
computation must set `jax_enable_x64` before creating arrays or compiling
functions; the raytracer project exposes this process-wide choice through
`jax.enable_x64` in its YAML configuration.

```python
from raytracer.config import configure_jax, load_config

config = load_config("configs/default.yaml")
configure_jax(config.jax)
```

```python
import jax.numpy as jnp
import mahakala as ma

def minkowski_metric(position, parameters):
    del position, parameters
    return jnp.diag(jnp.array([-1., 1., 1., 1.]))

s0 = ma.initialize_geodesics_at_camera(
    0., 60., 1000., -10., 10., 160,
    metric_fn=minkowski_metric,
    metric_params=(),
)
states, steps = ma.geodesic_integrator(
    10000, s0, 40, 1e-4, 0.,
    metric_fn=minkowski_metric,
    metric_params=(),
    step_size=0.01,
    escape_radius=1000.,
)
```

Generic metrics use a fixed, negative affine step so horizonless rays can pass
through the center. Set `inner_radius` to stop before an event horizon or
coordinate singularity; set `escape_radius` to stop after a ray has entered
and then left the integration domain. Both radii and `step_size` use the same
coordinate length unit as the metric. The historical adaptive, Kerr-specific
stepping remains in effect when no custom-metric options are supplied.

## Installation

Mahakala can be installed using pip

```bash
git clone https://github.com/liamedeiros/Mahakala.git
cd Mahakala
pip install .
```

## Demos

Demonstration notebooks can be found in the ```demos/``` folder within the root of this repository.

```demos/shadows.ipynb``` shows examples of how to find and plot geodesic trajectories as well as how to find the shadow boundary

```demos/grmhd_simple.ipynb``` shows how to use the helper utility functions in Mahakala to create an image from a GRMHD snapshot file (GRMHD snapshot not included in git repo)

```demos/grmhd_detailed.ipynb``` shows how to create an image from a GRMHD snapshot file going step by step tracing the geodesics, sampling the GRMHD file, and solving the radiative transfer equation (GRMHD snapshot not included in git repo)

Note that we do not include the GRMHD snapshot in the git repo due to the large file size, but please see [AthenaK](https://github.com/IAS-Astrophysics/athenak) for the GRMHD code that produced the files used in the demos

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
