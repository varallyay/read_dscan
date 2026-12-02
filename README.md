# read_dscan

Reader for Sphere Photonics d-scan raw measurement files (`*.dscan`).

The `.dscan` file is XOR-obfuscated with a 760-byte repeating key. After decoding, it holds a small
binary header (spectrometer pixel counts, number of insertion steps, integration times, averages,
plot ranges) followed by the measured data: the linear spectrum, the SHG wavelength axis, the glass
insertion axis and the full SHG d-scan trace. The format was reverse engineered; the full layout is
described in the docstring at the top of `read_dscan.py`.

## Requirements

- Python 3
- `numpy`, `matplotlib`
- `scipy` (for the phase retrieval)

```bash
pip install numpy matplotlib scipy
```

Keep `dscan_retrieval.py` next to `read_dscan.py`.

## Command-line usage

```bash
python3 read_dscan.py file1.dscan [file2.dscan ...] [outdir]
python3 read_dscan.py Example_files/*.dscan
python3 read_dscan.py Example_files/*.dscan --scale 7.2      # faster, dispersion scale fixed
```

| Option | Meaning |
|---|---|
| `-o DIR` | output folder (same as giving it after the files) |
| `--glass fs\|bk7` | wedge material, default `fs` (fused silica) |
| `--scale S` | mm of glass per unit of the insertion axis. Default: fitted from the trace |
| `--trust-spectrum` | use the measured spectrum as is, no amplitude correction |
| `--no-retrieval` | skip the phase retrieval (finishes in seconds) |

If `outdir` is not given, the results go to a `dscan_extracted` folder next to each input file.

For each file it prints a summary:

- the date and time of the measurement, integration times and averages
- the glass insertion range of the scan
- for the fundamental (linear) spectrum: the centroid wavelength and the **95% and 99% energy widths**.
  These are the bands that hold 95% / 99% of the spectral energy, with equal energy left out on each side.
- the **transform-limited pulse duration** (FWHM): the spectrum stored in the file with a flat phase,
  Fourier transformed. It is also given in optical cycles.
- the optimum glass insertion (where the total SHG signal is highest) and the 95% / 99% widths
  of the SHG spectrum there
- a warning if the spectrum is still above 1% of its peak where the recorded data ends. In that case
  the widths and the TL duration only cover the recorded part.

- the **retrieved pulse duration** (FWHM) from the phase retrieval, at the best insertion and at
  insertion 0, with its peak intensity relative to the transform limit, and the retrieval error

## Phase retrieval

`dscan_retrieval.py` fits the spectral phase so that the simulated SHG trace matches the measured
one (the d-scan method of Miranda et al., Opt. Express 20, 688 (2012)). The fit includes:

- the spectral phase, as a spline refined from 6 to 48 nodes
- an unknown spectral response of the SHG detection, solved exactly at every step
- a smooth correction of the spectral amplitude (switch off with `--trust-spectrum`). The narrow line
  at ~1030 nm in the linear spectrum comes out 4-6x weaker than measured: the SHG trace does not
  support that much energy in it.
- the dispersion scale: how many mm of wedge glass one unit of the insertion axis is. Each scale from
  1 to 13 is tried quickly, then the full fit runs at the best one. This takes about 1.5 minutes per
  file. With `--scale` given it takes about 30 s.

The retrieval error is the RMS difference between the measured and fitted traces, relative to the
trace maximum. Around 1% is a good fit. Always compare the two traces in `_retrieval.png`.

**Insertion axis.** With fused silica wedges, both example files fit best at about **7.2 mm of glass
per insertion unit** (7.15 and 7.29), i.e. about 150 fs^2 GDD per unit at 1000 nm. At 1 mm per unit
neither file fits (error above 4%). Both files agreeing suggests a fixed property of the setup, but
the cause is not known. Once it is confirmed, pass it with `--scale`.

Example results:

| | meas_20241212_115901 | meas_20250130_125910 |
|---|---|---|
| Retrieved pulse, best insertion | 10.0 fs (71% of TL peak) | 5.5 fs (85% of TL peak) |
| Transform limit, retrieved spectrum | 9.1 fs | 5.2 fs |
| Retrieval error | 0.78% | 1.03% |

For an input `meas.dscan` it writes:

| File | Content |
|---|---|
| `meas_dscan_trace.txt` | SHG d-scan trace, raw counts. Rows = insertion steps, columns = SHG wavelengths (tab separated) |
| `meas_shg_wavelength_nm.txt` | SHG wavelength axis [nm] (the trace's columns) |
| `meas_insertion_mm.txt` | Glass insertion axis [mm] (the trace's rows) |
| `meas_linear_spectrum.txt` | Linear spectrum: wavelength [nm], intensity |
| `meas_dscan_trace_APlot_xyz.txt` | Trace as a long x, y, z table (wavelength, insertion, intensity), for APlot's *Colour Surface (pcolor)* style |
| `meas_dscan_trace_APlot_xyz_<min>-<max>nm.txt` | Same, cropped to the SHG plot range stored in the file (e.g. `_385-600nm`) |
| `meas.npz` | All arrays in one compressed NumPy file |
| `meas_transform_limit.txt` | Transform-limited temporal intensity: time [fs], normalised intensity |
| `meas_info.txt` | The printed summary plus the raw header values |
| `meas_replot.png` | Preview: linear spectrum (95% / 99% bands shaded), SHG d-scan trace (optimum insertion marked), transform-limited pulse |
| `meas_retrieval.png` | Measured vs retrieved trace, measured vs retrieved spectrum with spectral phase, retrieved pulse vs transform limit |
| `meas_retrieved_pulse.txt` | Retrieved pulse at the best insertion: time [fs], intensity, phase [rad], TL intensity |
| `meas_retrieved_spectrum.txt` | Wavelength [nm], measured and retrieved spectrum, spectral phase [rad] at the best insertion |
| `meas_retrieval.npz` | All retrieval arrays (traces, response, spectrum, phase, pulse) |

## Using it from Python

```python
from read_dscan import read_dscan

d = read_dscan('meas.dscan')

trace     = d['trace']      # shape (n_insertion, n_wavelength), raw SHG counts
shg_wl    = d['shg_wl']     # SHG wavelengths [nm]
insertion = d['insertion']  # glass insertion [mm]
lin_wl    = d['lin_wl']     # linear spectrum wavelengths [nm]
lin_I     = d['lin_I']      # linear spectrum intensity

print(d['shg_int_time_ms'], d['shg_averages'], d['info'])
```

Other keys: `header_id`, `lin_int_time_ms`, `lin_averages`, `plot_ranges`
(linear wl min/max, SHG wl min/max in nm) and `extra` (trailing values, meaning unknown).

The analysis is available too:

```python
from read_dscan import read_dscan, analyse, summary

d = read_dscan('meas.dscan')
a = analyse(d)
a['tl_fwhm_fs']          # transform-limited FWHM [fs]
a['widths_nm'][0.95]     # (lo, hi) of the 95% energy band [nm]
a['opt_insertion_mm']    # insertion with maximum SHG [mm]
print('\n'.join(summary(d, a)))
```

The phase retrieval from Python:

```python
from read_dscan import read_dscan
from dscan_retrieval import retrieve

d = read_dscan('meas.dscan')
r = retrieve(d, glass='fs', scale=7.2)    # scale=None fits it
z = r.best_insertion()
t, intensity, phase, fwhm, peak = r.pulse(z)
print(f'{fwhm:.2f} fs, error {100 * r.err:.2f}%')
```

Data saved earlier as `.npz` can be loaded back with:

```python
import numpy as np
d = np.load('dscan_extracted/meas.npz')
trace = d['trace']
```
