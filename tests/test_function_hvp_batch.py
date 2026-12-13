"""Standalone HVPs and native batch calls, with analytical and wire tests."""

import os
import struct
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from pystan._function_gradient import GradientCompiler, _hessian_dispatch
from pystan._functions import StanFunction, _wrappers
from pystan.compatibility import compile_functions

CPP = """
// [[stan::function]]
double scalar(const double& x, const double& y, std::ostream* pstream__ = nullptr) {
  return hidden::scalar(x, y, pstream__);
}
// [[stan::function]]
int integer(const int& x, std::ostream* pstream__ = nullptr) {
  return hidden::integer(x, pstream__);
}
// [[stan::function]]
double wide(const Eigen::Matrix<double,-1,1>& x, std::ostream* pstream__ = nullptr) {
  return hidden::wide(x, pstream__);
}
"""
NATIVE = pytest.mark.skipif(
    os.environ.get("PYSTAN_RUN_NATIVE") != "1", reason="Native Stan not enabled"
)


def test_hvp_codegen():
    sigs, _ = _wrappers(CPP)
    code = _hessian_dispatch(CPP, sigs[0], (1, 0), hvp=True)
    assert code.index("append(arg1") < code.index("append(arg0")
    assert code.index("Codec<Eigen::VectorXd>::read(args)") < code.index("args.done()")
    assert "Mixed(x(i), direction(i))" in code
    assert code.count("stan::math::grad(") == 2
    assert "stan::math::hessian(f," not in code
    assert "Eigen::MatrixXd hessian" not in code


def test_batch_contract_and_lazy_build(monkeypatch, tmp_path):
    import pystan._function_gradient as module

    builds, calls = [], []

    def build(source, root, **options):
        builds.append((source, options))
        return tmp_path / "test.so"

    class Library:
        def evaluate(self, sig, args, seed, chain, threads):
            calls.append((sig, args, threads))
            return np.array([4.0, 3.0, 2.0, 1.0, 0.0])

        def _batch_entry(self, rows, workers):
            return None, bool(rows.shared)

        def evaluate_batch(
            self, sig, rows, threads, *, secondary_result=None, workers=1, message_sink=None
        ):
            calls.append((sig, rows, threads))
            if sig.result.base == "int":
                return [int(row[0]) for row in rows]
            return [np.array([4.0, 3.0, 2.0, 1.0, 0.0]) for _ in rows]

    monkeypatch.setattr(module._build, "build_model", build)
    monkeypatch.setattr(module._functions, "_loaded_library", lambda path: Library())
    sigs, _ = _wrappers(CPP)
    compiler = GradientCompiler(CPP, "// bridge", tmp_path)
    f = StanFunction(Library(), sigs[:1], compiler)
    with pytest.raises(ValueError, match="direction must have shape"):
        f.hvp(1.0, 2.0, direction=[1.0])
    for args, kwargs in [
        (([1.0], [1.0, 2.0]), {}),
        (([1.0], 2.0), {}),
        (([1.0], 2.0), {"broadcast": (1, 1)}),
        (([1.0], [2.0]), {"method": "invalid"}),
        (([1.0], [2.0]), {"method": "hvp"}),
        (([1.0], [2.0]), {"method": "value", "wrt": 0}),
        (([1.0], [2.0]), {"method": "gradient", "direction": [1.0, 2.0]}),
        (([1.0], [2.0]), {"method": "hvp", "direction": [[1.0]]}),
    ]:
        with pytest.raises(ValueError):
            f.batch(*args, **kwargs)
    assert f.batch([], []).shape == (0,)
    empty_v, empty_g, empty_hv = f.batch([], [], method="hvp", direction=[1.0, 2.0])
    assert empty_v.shape == (0,) and empty_g.shape == empty_hv.shape == (0, 2)
    assert not builds and not calls
    value, grad, hv = f.hvp(1.0, 2.0, direction=[1.0, 2.0], wrt=(1, 0))
    assert value == 4
    np.testing.assert_array_equal(grad, [3, 2])
    np.testing.assert_array_equal(hv, [1, 0])
    assert len(builds) == 1 and builds[0][1]["derivatives"] == "second"
    value, grad, hv = f.batch(
        [1.0, 2.0],
        2.0,
        broadcast=1,
        method="hvp",
        direction=[[1.0, 2.0], [3.0, 4.0]],
        wrt=(1, 0),
        threads=2,
    )
    assert len(builds) == 1 and len(calls) == 2
    assert value.shape == (2,) and grad.shape == hv.shape == (2, 2)
    assert calls[-1][2] == 2
    np.testing.assert_array_equal(calls[-1][1][1][-1], [3, 4])
    g = StanFunction(Library(), sigs[1:2], compiler)
    assert g.batch([1, 2]).dtype == np.int32
    with pytest.raises(ValueError, match="32-bit"):
        g.batch([1, 2**31])
    wide = StanFunction(Library(), sigs[2:], compiler)
    with pytest.raises(ValueError, match="1 GiB"):
        wide.batch(np.zeros((2, 10000)), method="hessian")
    assert len(builds) == 1


SOURCE = """
functions {
  real quadratic(real x, real y) { return x*x + 3*x*y + 2*y*y; }
  real nonlinear(matrix x, data real scale) {
    real a = x[1,1] + 2*x[1,2];
    real b = 3*x[2,1] + 4*x[2,2];
    return scale * (square(a) + a*b + exp(b));
  }
  real weighted(vector x, data real scale) { return scale * dot_self(x); }
  vector outputs(vector x) { return [square(x[1]), x[1]*x[2], x[1]]'; }
  real checked(real x) {
    if (x < 0) reject("negative row");
    print(x);
    return x*x;
  }
  vector varying(int n) { return rep_vector(1., n); }
  int integer_identity(int x) { return x; }
  real draw_rng(real x) { return normal_rng(x, 1); }
}
"""


@pytest.fixture(scope="module")
def native_functions():
    return compile_functions(SOURCE, build_jobs=1)


@pytest.mark.native
@NATIVE
def test_native_hvp_scalar(native_functions):
    f = native_functions.quadratic
    for d in ([1.0, 2.0], [-3.0, 4.0], [0.0, 0.0]):
        value, gradient, hv = f.hvp(2.0, 3.0, direction=d)
        assert value == 40
        np.testing.assert_allclose(gradient, [13, 18])
        np.testing.assert_allclose(hv, np.array([[2, 3], [3, 4]]) @ d, atol=1e-14)
    value, gradient, hv = f.hvp(2.0, 3.0, direction=[2.0, 1.0], wrt=(1, 0))
    np.testing.assert_allclose(gradient, [18, 13])
    np.testing.assert_allclose(hv, [11, 8])


@pytest.mark.native
@NATIVE
def test_native_hvp_nonlinear_c_order(native_functions):
    f = native_functions.nonlinear
    x = np.array([[0.25, 0.5], [0.1, -0.2]])[:, ::-1]
    v = np.array([0.5, 2.0, -1.0, 3.0])
    val, g, hv = f.hvp(x, 2.0, direction=v, wrt=0)
    h_val, h_g, h = f.hessian(x, 2.0, wrt=0)
    np.testing.assert_allclose(val, h_val, rtol=1e-13)
    np.testing.assert_allclose(g, h_g, rtol=1e-13)
    np.testing.assert_allclose(hv, h @ v, rtol=1e-13)


@pytest.mark.native
@NATIVE
def test_native_hvp_large_and_empty(native_functions):
    f = native_functions.weighted
    x = np.linspace(-1, 1, 12000)
    d = np.linspace(2, 0, x.size)
    val, g, hv = f.hvp(x, 3.0, direction=d, wrt=0)
    np.testing.assert_allclose(val, 3 * (x @ x))
    np.testing.assert_allclose(g, 6 * x)
    np.testing.assert_allclose(hv, 6 * d)
    with pytest.raises(ValueError, match="1 GiB"):
        f.hessian(x, 3.0, wrt=0)
    val, g, hv = f.hvp([], 3.0, direction=[], wrt=0)
    assert val == 0 and g.shape == hv.shape == (0,)


@pytest.mark.native
@NATIVE
def test_native_batch_values_and_derivatives(native_functions):
    f = native_functions.quadratic
    x = np.linspace(-2, 3, 11)[::-1]
    y = 2.0
    values = f.batch(x, y, broadcast=1)
    np.testing.assert_allclose(values, [f(t, y) for t in x])
    v, g = f.batch(x, y, broadcast=1, method="gradient")
    expected = np.stack([f.gradient(t, y)[1] for t in x])
    np.testing.assert_allclose(v, values)
    np.testing.assert_allclose(g, expected)
    v, g, h = f.batch(x, y, broadcast=1, method="hessian")
    np.testing.assert_allclose(v, values)
    np.testing.assert_allclose(g, expected)
    np.testing.assert_allclose(h, np.broadcast_to([[2, 3], [3, 4]], h.shape))
    d = np.stack([x, x**2], axis=-1)
    for direction in (d, [1.0, 2.0]):
        v, g, hv = f.batch(x, y, broadcast=1, method="hvp", direction=direction)
        np.testing.assert_allclose(v, values)
        np.testing.assert_allclose(g, expected)
        expected_hv = np.einsum("bij,bj->bi", h, np.broadcast_to(direction, (len(x), 2)))
        np.testing.assert_allclose(hv, expected_hv)
    np.testing.assert_array_equal(native_functions.integer_identity.batch([-2, 4]), [-2, 4])
    with pytest.raises(ValueError, match="explicit seed"):
        native_functions.draw_rng.batch([1.0, 2.0])


@pytest.mark.native
@NATIVE
def test_native_batch_jacobian_and_empty_coordinates(native_functions):
    f = native_functions.outputs
    x = np.array([[1.0, 2.0], [-2.0, 1.0], [4.0, 3.0]])
    v, j = f.batch(x, method="jacobian")
    expected = [f.jacobian(t) for t in x]
    np.testing.assert_allclose(v, np.stack([a for a, _ in expected]))
    np.testing.assert_allclose(j, np.stack([b for _, b in expected]))
    v, g, hv = native_functions.weighted.batch(
        np.empty((3, 0)), 2.0, broadcast=1, method="hvp", direction=[], wrt=0
    )
    np.testing.assert_array_equal(v, [0, 0, 0])
    assert g.shape == hv.shape == (3, 0)
    with pytest.raises(ValueError, match="equal result shapes"):
        native_functions.varying.batch([1, 2])


@pytest.mark.native
@NATIVE
def test_native_batch_recovery_messages_and_concurrency(native_functions, capsys):
    f = native_functions.checked
    with pytest.raises(RuntimeError, match="batch row 1.*negative row"):
        f.batch([1.0, -1.0, 3.0], method="hvp", direction=[1.0])
    assert capsys.readouterr().out == ""
    v, g, hv = f.batch([1.0, 2.0, 3.0], method="hvp", direction=[1.0])
    np.testing.assert_allclose(v, [1, 4, 9])
    np.testing.assert_allclose(g[:, 0], [2, 4, 6])
    np.testing.assert_allclose(hv[:, 0], [2, 2, 2])
    assert capsys.readouterr().out.splitlines() == ["1", "2", "3"]
    f = native_functions.quadratic
    with ThreadPoolExecutor(max_workers=4) as executor:
        results = list(
            executor.map(
                lambda i: f.batch([float(i), float(i + 1)], 2.0, broadcast=1, method="gradient"),
                range(8),
            )
        )
    for i, (v, g) in enumerate(results):
        x = np.array([i, i + 1.0])
        np.testing.assert_allclose(v, x * x + 6 * x + 8)
        np.testing.assert_allclose(g[:, 0], 2 * x + 6)


@pytest.mark.native
@NATIVE
def test_native_batch_malformed_wire(native_functions):
    f = native_functions.quadratic
    sig = f._signatures[0]
    library = f._library
    for payload in [
        struct.pack("<Q", 0),
        struct.pack("<QQ", 2, 0),
        struct.pack("<QQd", 1, 8, 2.0),
        struct.pack("<QQddQ", 1, 16, 2.0, 3.0, 0),
    ]:
        with pytest.raises(RuntimeError):
            library._invoke(library.batch_call, sig, payload, 0, 1, 1)
    np.testing.assert_array_equal(f.batch([2.0], [3.0]), [40.0])
