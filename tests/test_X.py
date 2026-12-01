"""
Tests for X chromosome modeling: PhiManip.phi_1D_X and Integration.one_pop_X.

theta0 is defined with the sex-averaged mutation rate u_A = (u_f+u_m)/2, so
the X mutation input is scaled by u_X/u_A = 2*(2+alpha)/(3*(1+alpha)),
independent of the breeding ratio beta. The drift variance is scaled by
Kv(beta) = (2*beta+4)*(beta+1)/(9*beta).
"""
import numpy
import pytest
import dadi

def mut_factor(alpha):
    return 2*(2+alpha)/(3*(1+alpha))

def Kv(beta):
    return (2*beta+4)*(beta+1)/(9*beta)

@pytest.fixture
def xx():
    return dadi.Numerics.default_grid(80)

def interior(phi):
    # Endpoints of phi are numerical conventions, so compare interior only.
    return phi[1:-1]

def test_neutral_baseline(xx):
    # With beta = alpha = 1, Ne_X = 3/4 Ne_A, so neutral phi = 3/4 * theta0*nu/x.
    for nu, theta0 in [(1, 1), (2.5, 3.0)]:
        phi = dadi.PhiManip.phi_1D_X(xx, nu=nu, theta0=theta0)
        expected = 0.75*nu*theta0/xx
        assert numpy.allclose(interior(phi), interior(expected), rtol=1e-12)

def test_beta_scaling(xx):
    # Neutral phi scales as 1/Kv(beta), and the mutation input does not
    # depend on beta.
    phi1 = dadi.PhiManip.phi_1D_X(xx, beta=1, alpha=2)
    for beta in [0.25, 2, 10]:
        phib = dadi.PhiManip.phi_1D_X(xx, beta=beta, alpha=2)
        assert numpy.allclose(interior(phib/phi1), Kv(1)/Kv(beta), rtol=1e-12)

def test_alpha_scaling_independent_of_beta(xx):
    # Pins the fix in commit e4e6aea: the alpha effect is u_X/u_A for every
    # beta. The Veeramah et al. (2014) factor, 2/(1+2*beta)*(1/(1+alpha)+beta),
    # gave a beta-dependent ratio here.
    for beta in [0.5, 1, 2]:
        phi_a1 = dadi.PhiManip.phi_1D_X(xx, beta=beta, alpha=1)
        for alpha in [0, 0.5, 3]:
            phi_a = dadi.PhiManip.phi_1D_X(xx, beta=beta, alpha=alpha)
            ratio = interior(phi_a/phi_a1)
            assert numpy.allclose(ratio, mut_factor(alpha), rtol=1e-12)

def test_genic_selection_matches_rescaled_autosome(xx):
    # For h = 0.5 and beta = alpha = 1, the X model has M and V both scaled
    # by 4/3 relative to the autosomal model, so phi_X = 3/4 * phi_A.
    for gamma in [-20, -2, 5]:
        phiX = dadi.PhiManip.phi_1D_X(xx, gamma=gamma, h=0.5)
        phiA = dadi.PhiManip.phi_1D(xx, gamma=gamma, h=0.5)
        assert numpy.allclose(interior(phiX), 0.75*interior(phiA), rtol=1e-6)

@pytest.mark.parametrize('beta,alpha', [(1, 1), (1, 3), (4, 0.5), (0.25, 3)])
def test_neutral_equilibrium_is_stationary(xx, beta, alpha):
    # Mutation input in one_pop_X must balance the analytic equilibrium.
    phi0 = dadi.PhiManip.phi_1D_X(xx, beta=beta, alpha=alpha, theta0=2.0)
    phi1 = dadi.Integration.one_pop_X(phi0, xx, 2.0, beta=beta, alpha=alpha,
                                      theta0=2.0)
    assert numpy.allclose(interior(phi1), interior(phi0), rtol=1e-10)

@pytest.mark.parametrize('gamma,h,beta,alpha', [(-2, 0.2, 0.25, 3),
                                                (5, 0.8, 2, 2),
                                                (-1, 0.5, 1, 1)])
def test_selected_equilibrium_is_stationary(xx, gamma, h, beta, alpha):
    # With selection, the integrator has O(dx^2) error, so compare spectra
    # with a tolerance that holds at 80 grid points. Stronger negative
    # selection makes rare high-frequency entries less accurate in relative
    # terms, as for the autosomal integrator.
    kw = dict(gamma=gamma, h=h, beta=beta, alpha=alpha)
    phi0 = dadi.PhiManip.phi_1D_X(xx, **kw)
    phi1 = dadi.Integration.one_pop_X(phi0, xx, 2.0, **kw)
    fs0 = dadi.Spectrum.from_phi(phi0, (20,), (xx,))
    fs1 = dadi.Spectrum.from_phi(phi1, (20,), (xx,))
    assert numpy.allclose(fs1, fs0, rtol=2e-2)

def test_integration_relaxes_to_new_alpha(xx):
    # Tests the integrator's mutation factor on its own: start at the
    # alpha = 1 equilibrium, integrate with alpha = 3, and check that phi
    # moves to the alpha = 3 equilibrium.
    phi0 = dadi.PhiManip.phi_1D_X(xx, beta=2, alpha=1)
    phi1 = dadi.Integration.one_pop_X(phi0, xx, 20.0, beta=2, alpha=3)
    target = dadi.PhiManip.phi_1D_X(xx, beta=2, alpha=3)
    assert numpy.allclose(interior(phi1), interior(target), rtol=1e-3)

def test_invalid_parameters(xx):
    phi = dadi.PhiManip.phi_1D_X(xx)
    with pytest.raises(ValueError):
        dadi.Integration.one_pop_X(phi, xx, 0.1, alpha=-1)
    with pytest.raises(ValueError):
        dadi.Integration.one_pop_X(phi, xx, 0.1, beta=0)
    with pytest.raises(ValueError):
        dadi.Integration.one_pop_X(phi, xx, 0.1, initial_t=0.2)
    with pytest.raises(NotImplementedError):
        dadi.Integration.one_pop_X(phi, xx, 0.1, nu=lambda t: 1+t)

def test_zero_time_and_frozen_return_copy(xx):
    phi = dadi.PhiManip.phi_1D_X(xx)
    for kw in [dict(T=0), dict(T=1, frozen=True)]:
        out = dadi.Integration.one_pop_X(phi, xx, **kw)
        assert numpy.array_equal(out, phi)
        assert out is not phi
