"""Reader for Sphere Photonics d-scan raw measurement files (*.dscan).

Format (reverse engineered from meas_20250130_125910.dscan):
  The whole file is XOR-obfuscated with a 760-byte repeating key:
      key[0] = 0, key[i] = (key[i-1] + (3 if i % 5 == 0 else 8)) % 190
  (i.e. 0, 8, 16, 24, 32, 35, 43, ... mod 190).
  Decrypted layout, little endian:
      int32   header id / version            (380)
      int32   nL   linear spectrometer pixels (1218)
      int32   nS   SHG spectrometer pixels    (2048)
      int32   nI   number of insertion steps  (128)
      int32   (1)
      float32 linear integration time [ms]
      float32 SHG integration time [ms]
      int32   linear averages
      int32   SHG averages
      float64 x4  plot ranges: linear wl min/max, SHG wl min/max [nm]
      float64 [nL]  linear wavelength [nm]
      float64 [nL]  linear spectrum (at current insertion)
      float64 [nS]  SHG wavelength [nm]
      float64 [nI]  glass insertion [mm]
      float64 [nI x nS]  SHG d-scan trace, row = insertion step
      .NET string (1-byte length prefix) -- measurement time / resolution
      float64 [...]  20 trailing values (meaning unknown)

Usage:  python3 read_dscan.py file1.dscan [file2.dscan ...] [outdir]
            [--glass fs|bk7] [--scale S] [--trust-spectrum] [--no-retrieval]
"""
import argparse
import struct
import sys
from pathlib import Path

import numpy as np

C_NM_PER_FS = 299.792458  # speed of light [nm/fs]
_trapz = getattr(np, "trapezoid", None) or np.trapz  # np.trapz is deprecated in NumPy 2


def _key(n=760):
    k = np.zeros(n, np.uint8)
    for i in range(1, n):
        k[i] = (int(k[i - 1]) + (3 if i % 5 == 0 else 8)) % 190
    return k


def read_dscan(path):
    raw = np.frombuffer(Path(path).read_bytes(), np.uint8)
    key = _key()
    b = (raw ^ key[np.arange(raw.size) % key.size]).tobytes()

    hdr_id, nL, nS, nI, _one = struct.unpack_from('<5i', b, 0)
    t_lin, t_shg = struct.unpack_from('<2f', b, 20)
    avg_lin, avg_shg = struct.unpack_from('<2i', b, 28)
    ranges = struct.unpack_from('<4d', b, 36)
    o = 68  # arrays start here

    def arr(n):
        nonlocal o
        a = np.frombuffer(b, '<f8', n, o).copy()
        o += 8 * n
        return a

    lin_wl, lin_I = arr(nL), arr(nL)
    shg_wl, insertion = arr(nS), arr(nI)
    trace = arr(nS * nI).reshape(nI, nS)
    slen = b[o]
    info = b[o + 1:o + 1 + slen].decode('latin-1')
    o += 1 + slen
    extra = np.frombuffer(b[o:o + (len(b) - o) // 8 * 8], '<f8').copy()

    return dict(header_id=hdr_id, lin_int_time_ms=t_lin, shg_int_time_ms=t_shg,
                lin_averages=avg_lin, shg_averages=avg_shg, plot_ranges=ranges,
                lin_wl=lin_wl, lin_I=lin_I, shg_wl=shg_wl, insertion=insertion,
                trace=trace, info=info, extra=extra)


def spectral_widths(wl, I, fractions=(0.95, 0.99)):
    """Centroid and the bands holding the given fractions of the spectral energy.

    For a fraction p the band runs from the (1-p)/2 to the (1+p)/2 point of
    the cumulative spectrum, so equal energy is left out on both sides.
    Negative (noise) values are set to zero first.
    """
    I = np.clip(I, 0, None)
    cum = np.concatenate([[0], np.cumsum(0.5 * (I[1:] + I[:-1]) * np.diff(wl))])
    cum /= cum[-1]
    bands = {}
    for p in fractions:
        lo, hi = np.interp([(1 - p) / 2, (1 + p) / 2], cum, wl)
        bands[p] = (lo, hi)
    centroid = _trapz(wl * I, wl) / _trapz(I, wl)
    return centroid, bands


def _fwhm(x, y):
    """FWHM of the peak of y, with linear interpolation at the half-maximum crossings."""
    i = int(np.argmax(y))
    half = y[i] / 2
    l = i
    while l > 0 and y[l] > half:
        l -= 1
    r = i
    while r < len(y) - 1 and y[r] > half:
        r += 1
    xl = np.interp(half, [y[l], y[l + 1]], [x[l], x[l + 1]])
    xr = np.interp(half, [y[r], y[r - 1]], [x[r], x[r - 1]])
    return xr - xl


def transform_limit(wl, I, n_spec=4096, n_fft=2 ** 17):
    """Transform-limited (flat spectral phase) temporal intensity of a spectrum.

    The spectrum is converted from wavelength to frequency (with the
    lambda^2 Jacobian), put on a uniform grid, given a flat phase and
    Fourier transformed. Returns (t [fs], intensity normalised to 1, FWHM [fs]).
    """
    I = np.clip(I, 0, None)
    nu = C_NM_PER_FS / wl                          # [1/fs]
    S = I * wl ** 2 / C_NM_PER_FS
    order = np.argsort(nu)
    nu, S = nu[order], S[order]
    grid = np.linspace(nu[0], nu[-1], n_spec)
    E = np.zeros(n_fft)
    E[:n_spec] = np.sqrt(np.interp(grid, nu, S))
    Et = np.fft.fftshift(np.fft.fft(E))
    P = np.abs(Et) ** 2
    P /= P.max()
    dnu = grid[1] - grid[0]
    t = (np.arange(n_fft) - n_fft // 2) / (n_fft * dnu)
    return t, P, _fwhm(t, P)


def analyse(d, edge_warn=0.01):
    """Pulse and spectrum figures of merit from a read_dscan() result."""
    wl, I = d['lin_wl'], np.clip(d['lin_I'], 0, None)
    res = {}
    res['centroid_nm'], res['widths_nm'] = spectral_widths(wl, I)
    res['tl_t'], res['tl_P'], res['tl_fwhm_fs'] = transform_limit(wl, I)
    res['tl_cycles'] = res['tl_fwhm_fs'] / (res['centroid_nm'] / C_NM_PER_FS)

    # Spectrum still strong where the recorded data stops (detector edge or
    # a region the acquisition software set to zero)?
    nz = np.flatnonzero(I > 0)
    warn = []
    for idx, side in ((nz[0], 'short'), (nz[-1], 'long')):
        if I[idx] > edge_warn * I.max():
            warn.append(f'spectrum is cut at {wl[idx]:.0f} nm on the {side}-wavelength side '
                        f'({100 * I[idx] / I.max():.1f}% of peak): widths and TL duration '
                        f'cover only the recorded part')
    res['warnings'] = warn

    # d-scan: optimum glass insertion = maximum of the total SHG signal
    tr = np.clip(d['trace'], 0, None)
    total = _trapz(tr, d['shg_wl'], axis=1)
    k = int(np.argmax(total))
    res['opt_insertion_mm'] = d['insertion'][k]
    res['opt_index'] = k
    res['shg_centroid_nm'], res['shg_widths_nm'] = spectral_widths(d['shg_wl'], tr[k])
    return res


def summary(d, a):
    """Human readable summary lines."""
    lines = [f"measurement:              {d['info']}",
             f"linear spectrometer:      {d['lin_int_time_ms']:g} ms x {d['lin_averages']} averages",
             f"SHG spectrometer:         {d['shg_int_time_ms']:g} ms x {d['shg_averages']} averages",
             f"d-scan:                   {d['trace'].shape[0]} insertion steps, "
             f"{d['insertion'][0]:.3f} to {d['insertion'][-1]:.3f} mm",
             f"fundamental spectrum centroid: {a['centroid_nm']:.1f} nm"]
    for p, (lo, hi) in a['widths_nm'].items():
        lines.append(f"  {100 * p:.0f}% energy width:        {hi - lo:6.1f} nm  ({lo:.1f} - {hi:.1f} nm)")
    lines.append(f"transform-limited pulse:  {a['tl_fwhm_fs']:.2f} fs FWHM "
                 f"({a['tl_cycles']:.2f} optical cycles at {a['centroid_nm']:.0f} nm)")
    lines.append(f"optimum insertion (max SHG): {a['opt_insertion_mm']:.3f} mm")
    for p, (lo, hi) in a['shg_widths_nm'].items():
        lines.append(f"  SHG {100 * p:.0f}% energy width:    {hi - lo:6.1f} nm  ({lo:.1f} - {hi:.1f} nm)")
    lines += [f"WARNING: {w}" for w in a['warnings']]
    return lines


def write_aplot_xyz(d, path, wl_range=None):
    """Long x, y, z table for the APlot 'Colour Surface (pcolor)' style.

    Tab separated, one header line with the column names, one row per grid
    point: every insertion for the first wavelength, then the next, ...
    """
    wl, ins, tr = d['shg_wl'], d['insertion'], d['trace']
    if wl_range is not None:
        keep = (wl >= wl_range[0]) & (wl <= wl_range[1])
        wl, tr = wl[keep], tr[:, keep]
    X, Y = np.meshgrid(wl, ins, indexing='ij')      # X varies slowest
    table = np.column_stack([X.ravel(), Y.ravel(), tr.T.ravel()])
    with open(path, 'w') as f:
        f.write('Wavelength (nm)\tInsertion (mm)\tSHG intensity (counts)\n')
        np.savetxt(f, table, fmt=('%.6f', '%.6f', '%.4f'), delimiter='\t')


def retrieval_summary(r, scale_fitted):
    """Summary lines and key numbers of a phase retrieval."""
    from dscan_retrieval import GLASS_NAMES, gdd
    zb = r.best_insertion()
    t, P, ph, fwhm, peak = r.pulse(zb)
    fwhm0, peak0 = r.pulse(0.0)[3:]
    tl = r.transform_limit()[3]
    how = 'fitted' if scale_fitted else 'given'
    lines = [
        f"phase retrieval:          {GLASS_NAMES[r.glass]} wedges, {r.scale:.2f} mm glass per "
        f"insertion unit ({how}), trace error {100 * r.err:.2f}%",
        f"  retrieved pulse at best insertion ({zb:.3f}): {fwhm:.2f} fs FWHM, "
        f"peak {100 * peak:.0f}% of transform limit",
        f"  retrieved pulse at insertion 0:     {fwhm0:.2f} fs FWHM, "
        f"peak {100 * peak0:.0f}% of transform limit",
        f"  transform limit of retrieved spectrum: {tl:.2f} fs FWHM",
    ]
    if scale_fitted and abs(r.scale - 1) > 0.2:
        lines.append(f"NOTE: the trace fits best with {r.scale:.2f}x the {GLASS_NAMES[r.glass]} dispersion "
                     f"per insertion unit ({r.scale * gdd(r.glass, 1000):.0f} fs^2 GDD per unit at 1000 nm). "
                     f"Check what the insertion axis measures, or pass --scale to fix it")
    return lines, zb


def write_retrieval(r, zb, out, stem):
    """Text files and figure of a phase retrieval."""
    import matplotlib.pyplot as plt
    t, P, ph, fwhm, peak = r.pulse(zb)
    ttl, Ptl, _, fwhm_tl, _ = r.transform_limit()
    keep = np.abs(t) <= 300
    np.savetxt(out / f'{stem}_retrieved_pulse.txt',
               np.column_stack([t[keep], P[keep], ph[keep], np.interp(t[keep], ttl, Ptl)]),
               fmt='%.6f', delimiter='\t',
               header=f'pulse at best insertion {zb:.4f}: time_fs\tintensity\tphase_rad\t'
                      f'transform_limited_intensity')
    wl, Im, Ir, sph = r.spectrum(zb)
    np.savetxt(out / f'{stem}_retrieved_spectrum.txt', np.column_stack([wl, Im, Ir, sph]),
               fmt='%.6f', delimiter='\t',
               header=f'at best insertion {zb:.4f}: wavelength_nm\tmeasured_intensity\t'
                      f'retrieved_intensity\tspectral_phase_rad')
    I, mu = r.simulate()
    wl_shg = C_NM_PER_FS / r.nu[r.mask]
    np.savez_compressed(out / f'{stem}_retrieval.npz', shg_wl=wl_shg, insertion=r.z,
                        measured=r.M, retrieved=mu * I, response=mu, wavelength=wl,
                        spectrum_measured=Im, spectrum_retrieved=Ir, spectral_phase=sph,
                        time=t[keep], pulse=P[keep], temporal_phase=ph[keep])

    fig, ax = plt.subplots(1, 4, figsize=(22, 4.4))
    vmax = r.M.max()
    for a_, data, title in ((ax[0], r.M, 'Measured (background removed)'),
                            (ax[1], mu * I, f'Retrieved (error {100 * r.err:.2f}%)')):
        a_.pcolormesh(wl_shg, r.z, data, shading='auto', cmap='jet', vmin=0, vmax=vmax)
        a_.set(xlabel='Wavelength (nm)', ylabel='Insertion', title=title)
    ax[2].plot(wl, Im, 'k', lw=0.8, label='measured')
    ax[2].plot(wl, Ir, 'r', label='retrieved')
    ax[2].set(xlabel='Wavelength (nm)', ylabel='Intensity (norm.)',
              title='Spectrum and phase at best insertion')
    ax[2].legend(loc='upper left')
    a2 = ax[2].twinx()
    w = Ir > 0.01 * Ir.max()
    a2.plot(wl[w], sph[w], 'g')
    a2.set_ylabel('Phase (rad)', color='g')
    ax[3].plot(t, P, 'b', label=f'retrieved {fwhm:.2f} fs')
    ax[3].plot(ttl, Ptl, 'k--', lw=0.8, label=f'transform limit {fwhm_tl:.2f} fs')
    ax[3].set(xlim=(-8 * fwhm, 8 * fwhm), xlabel='Time (fs)', ylabel='Intensity (norm.)',
              title=f'Pulse at best insertion ({zb:.3f})')
    ax[3].legend(loc='upper right')
    fig.tight_layout()
    fig.savefig(out / f'{stem}_retrieval.png', dpi=130)
    plt.close(fig)


def process(src, out, glass='fs', scale=None, fit_amp=True, do_retrieval=True):
    out.mkdir(exist_ok=True)
    d = read_dscan(src)
    a = analyse(d)
    stem = src.stem
    print(f'== {src.name}', flush=True)

    np.savetxt(out / f'{stem}_shg_wavelength_nm.txt', d['shg_wl'], fmt='%.6f')
    np.savetxt(out / f'{stem}_insertion_mm.txt', d['insertion'], fmt='%.6f')
    np.savetxt(out / f'{stem}_dscan_trace.txt', d['trace'], fmt='%.6f', delimiter='\t',
               header=f'SHG d-scan trace (raw counts): {d["trace"].shape[0]} rows = insertion steps, '
                      f'{d["trace"].shape[1]} columns = SHG wavelengths')
    np.savetxt(out / f'{stem}_linear_spectrum.txt', np.column_stack([d['lin_wl'], d['lin_I']]),
               fmt='%.6f', delimiter='\t', header='wavelength_nm\tintensity')
    write_aplot_xyz(d, out / f'{stem}_dscan_trace_APlot_xyz.txt')
    shg_lo, shg_hi = d['plot_ranges'][2:]
    write_aplot_xyz(d, out / f'{stem}_dscan_trace_APlot_xyz_{shg_lo:g}-{shg_hi:g}nm.txt',
                    wl_range=(shg_lo, shg_hi))
    keep = np.abs(a['tl_t']) <= 10 * a['tl_fwhm_fs']
    np.savetxt(out / f'{stem}_transform_limit.txt',
               np.column_stack([a['tl_t'][keep], a['tl_P'][keep]]),
               fmt='%.6f', delimiter='\t', header='time_fs\tintensity (transform limited, normalised)')
    np.savez_compressed(out / f'{stem}.npz', **{k: v for k, v in d.items() if isinstance(v, np.ndarray)})

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    lines = summary(d, a)
    if do_retrieval:
        from dscan_retrieval import retrieve
        r = retrieve(d, glass=glass, scale=scale, fit_amp=fit_amp)
        rlines, zb = retrieval_summary(r, scale is None)
        lines += rlines
        write_retrieval(r, zb, out, stem)

    with open(out / f'{stem}_info.txt', 'w') as f:
        for line in lines:
            f.write(line + '\n')
        f.write('\n')
        for k in ('header_id', 'plot_ranges'):
            f.write(f'{k}: {d[k]}\n')
        f.write(f'trace shape (insertion, wavelength): {d["trace"].shape}\n')
        f.write(f'extra trailing values: {d["extra"].tolist()}\n')

    fig, ax = plt.subplots(1, 3, figsize=(19, 4.2))
    ax[0].plot(d['lin_wl'], d['lin_I'], 'r')
    for p, (lo, hi) in a['widths_nm'].items():
        ax[0].axvspan(lo, hi, color='grey', alpha=0.15, lw=0)
    ax[0].set(xlim=d['plot_ranges'][:2], xlabel='Wavelength (nm)', ylabel='Intensity (a.u.)',
              title='Linear Spectrum (shaded: 95% / 99% energy)')
    im = ax[1].pcolormesh(d['shg_wl'], d['insertion'], d['trace'], shading='auto', cmap='jet')
    ax[1].axhline(a['opt_insertion_mm'], color='w', ls='--', lw=0.8)
    ax[1].set(xlim=d['plot_ranges'][2:], xlabel='Wavelength (nm)', ylabel='Insertion (mm)',
              title='SHG d-scan (raw, from .dscan)')
    fig.colorbar(im, ax=ax[1])
    ax[2].plot(a['tl_t'][keep], a['tl_P'][keep], 'b')
    ax[2].set(xlim=(-5 * a['tl_fwhm_fs'], 5 * a['tl_fwhm_fs']), xlabel='Time (fs)',
              ylabel='Intensity (norm.)', title=f'Transform limit: {a["tl_fwhm_fs"]:.2f} fs FWHM')
    fig.tight_layout()
    fig.savefig(out / f'{stem}_replot.png', dpi=130)
    plt.close(fig)

    for line in lines:
        print('   ' + line)
    print(f'   results written to {out}', flush=True)


def main():
    ap = argparse.ArgumentParser(description='Extract and analyse Sphere Photonics .dscan files.')
    ap.add_argument('paths', nargs='+', type=Path,
                    help='.dscan files, optionally followed by an output folder')
    ap.add_argument('-o', '--outdir', type=Path, help='output folder (default: dscan_extracted '
                    'next to each input file)')
    ap.add_argument('--glass', choices=['fs', 'bk7'], default='fs',
                    help='wedge material: fs = fused silica (default), bk7 = N-BK7')
    ap.add_argument('--scale', type=float, help='mm of glass per unit of the insertion axis '
                    '(default: fitted from the trace)')
    ap.add_argument('--trust-spectrum', action='store_true',
                    help='use the measured spectrum as is, do not fit an amplitude correction')
    ap.add_argument('--no-retrieval', action='store_true', help='skip the phase retrieval')
    args = ap.parse_args()
    srcs = [p for p in args.paths if p.suffix.lower() == '.dscan']
    rest = [p for p in args.paths if p.suffix.lower() != '.dscan']
    outdir = args.outdir or (rest[0] if rest else None)
    for src in srcs:
        process(src, outdir or src.parent / 'dscan_extracted', glass=args.glass, scale=args.scale,
                fit_amp=not args.trust_spectrum, do_retrieval=not args.no_retrieval)


if __name__ == '__main__':
    main()
