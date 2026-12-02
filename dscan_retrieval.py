"""Phase retrieval for SHG d-scan traces read by read_dscan.py.

Model (Miranda et al., Opt. Express 20, 688 (2012)):
    E_z(w)  = A(w) exp(i [phi(w) + s k_glass(w) z])     pulse after insertion z
    S_z(W)  = | FT[ E_z(t)^2 ] |^2                         SHG spectrum
    M_z(W) ~= mu(W) S_z(W)                                 measured trace
A(w):  fundamental amplitude. Starts from the measured linear spectrum and,
       optionally, gets a smooth correction factor exp(c(w)) fitted as well.
z:     insertion axis of the .dscan file.
s:     mm of glass per unit of the insertion axis (dispersion scale). Fitted
       if not given.
mu(W): unknown spectral response of the SHG detection, solved in closed form
       at every step.
phi(w) (and c(w)) are cubic splines whose node values are fitted with L-BFGS
(analytic gradient), going from a few to many nodes.

The retrieved phi(w) is the phase of the pulse at insertion 0. The pulse at any
other insertion follows by adding s k_glass(w) z.
"""
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize

C_NM_PER_FS = 299.792458
C_MM_PER_FS = 2.99792458e-4

# Sellmeier coefficients (B_i, C_i [um^2]): Malitson fused silica, Schott N-BK7
SELLMEIER = {
    'fs': ((0.6961663, 0.0684043 ** 2), (0.4079426, 0.1162414 ** 2), (0.8974794, 9.896161 ** 2)),
    'bk7': ((1.03961212, 0.00600069867), (0.231792344, 0.0200179144), (1.01046945, 103.560653)),
}
GLASS_NAMES = {'fs': 'fused silica', 'bk7': 'N-BK7'}
AMP_BOUNDS = (-3.0, 1.0)       # ln of the amplitude correction at the spline nodes


def refractive_index(glass, wl_nm):
    l2 = (np.asarray(wl_nm) / 1000.0) ** 2
    return np.sqrt(1 + sum(B * l2 / (l2 - C) for B, C in SELLMEIER[glass]))


def gdd(glass, wl_nm, h=1e-3):
    """Group delay dispersion [fs^2/mm] of the glass at wl_nm."""
    w = 2 * np.pi * C_NM_PER_FS / wl_nm
    k = lambda w: w * refractive_index(glass, 2 * np.pi * C_NM_PER_FS / w) / C_MM_PER_FS
    return (k(w + h) - 2 * k(w) + k(w - h)) / h ** 2


def _fwhm(x, y):
    i = int(np.argmax(y))
    half = y[i] / 2
    l, r = i, i
    while l > 0 and y[l] > half:
        l -= 1
    while r < len(y) - 1 and y[r] > half:
        r += 1
    xl = np.interp(half, [y[l], y[l + 1]], [x[l], x[l + 1]])
    xr = np.interp(half, [y[r], y[r - 1]], [x[r], x[r - 1]])
    return xr - xl


class DscanRetrieval:
    """Grids, data and fit for one measurement, one glass and one dispersion scale."""

    def __init__(self, d, glass='fs', scale=1.0, n=2048, dnu=0.0005, spec_floor=1e-3,
                 shg_range=None):
        self.glass, self.scale, self.n, self.dnu = glass, scale, n, dnu
        self.nu = np.arange(n) * dnu                       # [1/fs], bin k = k*dnu
        self.z = np.asarray(d['insertion'], float)

        # measured fundamental amplitude on the frequency grid (lambda^2 Jacobian)
        wl, I = d['lin_wl'], np.clip(d['lin_I'], 0, None)
        nu_m, S_m = C_NM_PER_FS / wl[::-1], (I * wl ** 2)[::-1]
        S = np.interp(self.nu, nu_m, S_m, left=0, right=0)
        S[S < spec_floor * S.max()] = 0
        self.sup = np.flatnonzero(S > 0)
        self.nus = self.nu[self.sup]
        if 2 * self.nus[-1] >= n * dnu:
            raise ValueError('frequency grid too small for the SHG band')
        A = np.sqrt(S[self.sup])
        # scale so the transform-limited SHG peak is 1
        E = np.zeros(n, complex)
        E[self.sup] = A
        e = np.fft.ifft(E)
        self.A0 = A / np.abs(np.fft.fft(e * e)).max() ** 0.5
        self.A = self.A0.copy()

        # glass dispersion per insertion unit, constant and group delay removed
        k = 2 * np.pi * self.nus * refractive_index(glass, C_NM_PER_FS / self.nus) / C_MM_PER_FS
        p = np.polyfit(self.nus, k, 1, w=A)
        self.k = scale * (k - np.polyval(p, self.nus))
        self.kz = self.z[:, None] * self.k[None, :]

        # measured trace on the SHG frequency grid, background removed, max = 1
        shg_wl = d['shg_wl']
        tr = d['trace'] - np.percentile(d['trace'], 5, axis=0, keepdims=True)
        tr = np.clip(tr, 0, None) * shg_wl ** 2
        lo, hi = shg_range if shg_range is not None else d['plot_ranges'][2:]
        self.mask = np.flatnonzero((self.nu >= C_NM_PER_FS / hi) & (self.nu <= C_NM_PER_FS / lo))
        nu_shg = C_NM_PER_FS / shg_wl[::-1]
        M = np.array([np.interp(self.nu[self.mask], nu_shg, row[::-1]) for row in tr])
        self.M = M / M.max()
        self.eps = 1e-8 * len(self.z)
        self.phi = -self.k * self.z[np.argmax(self.M.sum(1))]   # start: compressed at max SHG
        self.err = None

    # -- model --------------------------------------------------------------
    def _basis(self, K):
        nodes = np.linspace(self.nus[0], self.nus[-1], K)
        return nodes, CubicSpline(nodes, np.eye(K), axis=0)(self.nus)

    def _field(self, A, phi, kz):
        E = np.zeros((kz.shape[0], self.n), complex)
        E[:, self.sup] = A * np.exp(1j * (phi[None, :] + kz))
        return E

    def simulate(self, phi=None, A=None):
        """Simulated SHG trace (insertion x mask) and response mu."""
        phi = self.phi if phi is None else phi
        A = self.A if A is None else A
        e = np.fft.ifft(self._field(A, phi, self.kz), axis=1)
        I = np.abs(np.fft.fft(e * e, axis=1)[:, self.mask]) ** 2
        mu = (self.M * I).sum(0) / ((I * I).sum(0) + self.eps)
        return I, mu

    def _cost_grad(self, theta, B, fit_amp):
        K = B.shape[1]
        phi = B @ theta[:K]
        A = self.A0 * np.exp(B @ theta[K:]) if fit_amp else self.A
        E = self._field(A, phi, self.kz)
        e = np.fft.ifft(E, axis=1)
        S = np.fft.fft(e * e, axis=1)[:, self.mask]
        I = np.abs(S) ** 2
        mu = (self.M * I).sum(0) / ((I * I).sum(0) + self.eps)
        res = mu * I - self.M
        C = (res ** 2).sum() + self.eps * (mu ** 2).sum()
        # adjoint gradient (mu held fixed, valid because mu is optimal)
        a = np.zeros_like(E)
        a[:, self.mask] = 2 * res * mu * np.conj(S)
        Eh = (E * np.fft.ifft(2 * e * np.fft.fft(a, axis=1), axis=1))[:, self.sup].sum(0)
        grad = [B.T @ (-2 * np.imag(Eh))]
        if fit_amp:
            grad.append(B.T @ (2 * np.real(Eh)))
        scale = 1.0 / (self.M ** 2).sum()
        return C * scale, np.concatenate(grad) * scale

    def error(self):
        """RMS difference between measured and fitted trace, relative to its max."""
        I, mu = self.simulate()
        return np.sqrt(np.mean((mu * I - self.M) ** 2))

    # -- fit ------------------------------------------------------------------
    def retrieve(self, nodes=(6, 12, 24, 48), fit_amp=True, maxiter=400):
        phi, c = self.phi, np.log(self.A / self.A0)
        for K in nodes:
            node_nu, B = self._basis(K)
            theta = np.interp(node_nu, self.nus, phi)
            bounds = [(None, None)] * K
            if fit_amp:
                theta = np.concatenate([theta, np.clip(np.interp(node_nu, self.nus, c), *AMP_BOUNDS)])
                bounds += [AMP_BOUNDS] * K
            r = minimize(self._cost_grad, theta, args=(B, fit_amp), jac=True, method='L-BFGS-B',
                         bounds=bounds, options=dict(maxiter=maxiter, ftol=1e-13, gtol=1e-10))
            phi = B @ r.x[:K]
            if fit_amp:
                c = B @ r.x[K:]
                self.A = self.A0 * np.exp(c)
        self.phi = phi
        self.err = self.error()
        return self.err

    # -- results --------------------------------------------------------------
    def pulse(self, z=0.0, phi=None, A=None, pad=8):
        """Pulse at insertion z: t [fs], intensity (max 1), temporal phase [rad],
        FWHM [fs], peak intensity relative to the transform limit of A."""
        phi = self.phi if phi is None else phi
        A = self.A if A is None else A
        N = self.n * pad
        E = np.zeros(N, complex)
        E[self.sup] = A * np.exp(1j * (phi + self.k * z))
        e = np.fft.fftshift(np.fft.ifft(E))
        e = np.roll(e, N // 2 - int(np.argmax(np.abs(e))))
        t = (np.arange(N) - N // 2) / (N * self.dnu)
        P = np.abs(e) ** 2
        Etl = np.zeros(N)
        Etl[self.sup] = A
        peak = P.max() / (np.abs(np.fft.ifft(Etl)) ** 2).max()
        ph = np.angle(e * np.exp(-1j * np.angle(e[N // 2])))
        return t, P / P.max(), ph, _fwhm(t, P), peak

    def transform_limit(self, A=None):
        A = self.A if A is None else A
        return self.pulse(phi=np.zeros_like(self.nus), z=0, A=A)

    def best_insertion(self, n=401):
        """Insertion with the highest peak intensity."""
        zs = np.linspace(self.z[0], self.z[-1], n)
        E = self._field(self.A, self.phi, zs[:, None] * self.k[None, :])
        peak = (np.abs(np.fft.ifft(E, axis=1)) ** 2).max(1)
        return zs[int(np.argmax(peak))]

    def spectrum(self, z=0.0):
        """Wavelength [nm], measured and retrieved intensity (per nm, retrieved
        max = 1), spectral phase [rad] at insertion z with constant and linear
        terms removed."""
        nus = self.nus
        ph = self.phi + self.k * z
        ph = ph - np.polyval(np.polyfit(nus, ph, 1, w=self.A), nus)
        jac = nus ** 2
        Ir, Im = self.A ** 2 * jac, self.A0 ** 2 * jac
        n = Ir.max()
        return (C_NM_PER_FS / nus)[::-1], (Im / n)[::-1], (Ir / n)[::-1], ph[::-1]


def retrieve(d, glass='fs', scale=None, fit_amp=True, scales=(1, 2, 4, 6, 7, 8, 10, 13),
             verbose=True):
    """Full retrieval. With scale=None the dispersion scale (mm glass per unit
    of the insertion axis) is fitted: a quick retrieval for each value in
    `scales`, a parabola through the best three, then the full retrieval there.
    Returns the DscanRetrieval object; .scan holds (scale, error) pairs."""
    scan = []
    if scale is None:
        for s in scales:
            r = DscanRetrieval(d, glass, s)
            r.retrieve(nodes=(6, 12, 24), fit_amp=fit_amp, maxiter=200)
            scan.append((s, r.err))
            if verbose:
                print(f'   dispersion scale {s:5.2f}: error {100 * r.err:.2f}%', flush=True)
        ss, ee = np.array(scan).T
        i = int(np.clip(np.argmin(ee), 1, len(ss) - 2))
        a, b, _ = np.polyfit(ss[i - 1:i + 2], ee[i - 1:i + 2], 2)
        scale = -b / (2 * a) if a > 0 else ss[np.argmin(ee)]
        scale = float(np.clip(scale, ss[i - 1], ss[i + 1]))
    r = DscanRetrieval(d, glass, scale)
    r.retrieve(fit_amp=fit_amp)
    r.scan = scan
    if verbose:
        print(f'   final retrieval at scale {scale:.2f}: error {100 * r.err:.2f}%', flush=True)
    return r
