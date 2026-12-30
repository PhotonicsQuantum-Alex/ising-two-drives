# Coherent Gibbs states with two Ising drives

**Yu-Zhuo Li, Chen Tian, and Ke-Mi Xu** · Beijing Institute of Technology

Research code for *Graph-independent preparation of high-temperature coherent Gibbs states with two Ising drives*.

This project implements the two-drive protocol, generates the simulation data, and renders the five main figures and five supplemental figures. The full calculation runs on a CPU. The repository includes the reference data and finished figures so that each stage can also run independently.

[![Two-drive pulse sequence and ring calculation](figures/two_drives.png)](figures/two_drives.pdf)

## Quick start

Use Python 3.12. The tested environment used Python 3.12.9 and the package versions in [requirements.txt](requirements.txt). Run these commands from the directory containing this README.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run.py demo
```

On Windows PowerShell, activate the environment with `.venv\Scripts\Activate.ps1`. The demo prepares the three-spin path. At `h=0.1`, its infidelity is approximately `1.2926554e-5`. Halving `h` reduces the error by a factor approaching 64.

### Reproduce the entire study

```sh
python run.py all
```

The command creates graph instances from seeds, computes the data, runs numerical and symbolic checks, then redraws every figure from the newly generated files. The results go to `replay/data/` and `replay/figures/`. The original [data](data/) and [figures](figures/) remain available for comparison. A second run reuses the same output paths. Use `--workdir run2` for a separate run or `--workers 1` for serial optimization. The default is four workers.

| Task | Command | Input |
| --- | --- | --- |
| Try the method | `python run.py demo` | Three-spin example |
| Check the supplied results | `python run.py check --published` | `data/` |
| Redraw all figures without simulations | `python run.py plot --published` | `data/` |
| Generate all data from scratch | `python run.py data` | Graph definitions, seeds and analytic formulas |
| Validate the new data | `python run.py check` | `replay/data/` |
| Plot the new data | `python run.py plot` | `replay/data/` |

The flag `--published` selects the supplied manuscript data. The plot commands write vector PDFs and 300 dpi PNGs to the work directory. The full study requires no network access after installation, no hardware backend and no LaTeX installation.

## Method

For an Ising interaction $H=\sum_{i<j} W_{ij} Z_i Z_j$, the target has amplitudes proportional to $e^{-h E_s}$ at inverse temperature $2h$. The input is the uniform superposition. Each layer applies $e^{-i\gamma H/2}$ followed by $e^{-i\beta\sum_i X_i/2}$. Two forward layers with graph-independent angles match the target ray through second order in $h$. For each fixed graph the resulting infidelity is $O(h^6)$ at high temperature.

```python
from ising_drives import angles, energies, metrics, prepare, target

edges = [(0, 1, 1.0), (1, 2, 1.0)]
n, h = 3, 0.1
psi = prepare(n, edges, h)
goal = target(energies(n, edges), h)
print(angles(h))            # gamma_1, beta_1, gamma_2, beta_2 in radians
print(metrics(psi, goal))   # error, tv, kl, h2
```

Supply each undirected bond once as `(i, j, weight)` with zero-based indices and real weights. Spin 0 is the least significant bit of a computational basis index. Full state vectors require $2^n$ complex amplitudes. The large-chain examples use transfer matrices, and the even-ring curves use independent momentum modes.

| Directory | Role |
| --- | --- |
| [ising_drives/](ising_drives/) | Pulse construction, state propagation, derivatives, graph corrections, exact modes and local observables |
| [experiments/](experiments/) | Seeded graph construction, optimization, noise models and numerical series |
| [data/](data/) | 15 CSV files and one JSON graph collection |
| [plotting/](plotting/) | Data selection, statistics, rendering and shared figure style |
| [figures/](figures/) | Ten vector PDFs and ten matching PNG previews |
| [checks/](checks/) | Independent propagation, analytic comparisons, table audits and numerical bounds |

## From code to data

The files contain numerical simulations and analytic evaluations. All paths in the middle column are relative to [data/](data/). Counts exclude CSV headers.

| Generator in experiments/ | Output | Contents |
| --- | --- | --- |
| [prepare_benchmark.py](experiments/prepare_benchmark.py) | [graphs.json](data/graphs.json) | 51 coupling assignments with realized edges and weights |
| [prepare_benchmark.py](experiments/prepare_benchmark.py) | [temperature.csv](data/temperature.csv) | 3,927 rows covering 51 assignments, 11 temperatures and seven schedules |
| [prepare_benchmark.py](experiments/prepare_benchmark.py) | [cost.csv](data/cost.csv) | 1,770 resource and fit records including additional baselines |
| [budget.py](experiments/budget.py) | [budget.csv](data/budget.csv) | 1,040 fixed and fitted schedules under the common angle cap |
| [one_box.py](experiments/one_box.py) | [one_box.csv](data/one_box.csv) | 126 one-drive subdivision estimates |
| [matched_scale.py](experiments/matched_scale.py) | [scale.csv](data/scale.csv) | Eight weighted graphs rescaled to unit rms bond strength |
| [parent_energy.py](experiments/parent_energy.py) | [parent.csv](data/parent.csv) | 692 energy and fidelity records, including finite-graph contractions |
| [preparation_noise.py](experiments/preparation_noise.py) | [controls.csv](data/controls.csv), [channels.csv](data/channels.csv) | 20,817 control realizations and 216 density-matrix calculations |
| [curves.py](experiments/curves.py) | [ring_modes.csv](data/ring_modes.csv), [regular.csv](data/regular.csv) | 75 ring calculations and 10 regular-graph coefficients |
| [curves.py](experiments/curves.py) | [sampler.csv](data/sampler.csv), [probabilities.csv](data/probabilities.csv) | Ten sets of sampler angles and all eight basis probabilities per set |
| [curves.py](experiments/curves.py) | [path_fidelity.csv](data/path_fidelity.csv), [path_scaling.csv](data/path_scaling.csv), [observables.csv](data/observables.csv) | 174 path fidelities, 18 size-scaling records and 48 local signals |

The first nine files retain the original numerical release. The seven tables from `curves.py` store the quantities previously computed during plotting. The plots read the numerical series from disk. Ratios, quartiles, axis transformations and the schematic in Fig. 1(a) are constructed during rendering.

## From data to figures

| Figure | Numerical inputs | Plotting module | Images |
| --- | --- | --- | --- |
| 1 · Pulse sequence and even ring | ring_modes | [protocol](plotting/protocol.py) | [PDF](figures/two_drives.pdf) · [PNG](figures/two_drives.png) |
| 2 · Exact sampler | sampler, probabilities | [plot_results](plotting/plot_results.py) | [PDF](figures/sampling.pdf) · [PNG](figures/sampling.png) |
| 3 · Error geometry | temperature, regular | [plot_results](plotting/plot_results.py) | [PDF](figures/geometry.pdf) · [PNG](figures/geometry.png) |
| 4 · Chain fidelity and phase signals | path_fidelity, observables | [physical](plotting/physical.py) | [PDF](figures/physical.pdf) · [PNG](figures/physical.png) |
| 5 · Matched interaction budget | budget | [physical](plotting/physical.py) | [PDF](figures/budget.pdf) · [PNG](figures/budget.png) |
| S1 · Parent energy | path_scaling, parent | [parent](plotting/parent.py) | [PDF](figures/parent.pdf) · [PNG](figures/parent.png) |
| S2 · Sizes and couplings | temperature | [plot_results](plotting/plot_results.py) | [PDF](figures/extended.pdf) · [PNG](figures/extended.png) |
| S3 · Control errors and gaps | controls | [plot_results](plotting/plot_results.py) | [PDF](figures/controls.pdf) · [PNG](figures/controls.png) |
| S4 · Depolarization | channels | [plot_results](plotting/plot_results.py) | [PDF](figures/channels.pdf) · [PNG](figures/channels.png) |
| S5 · Temperature dependence | temperature | [plot_results](plotting/plot_results.py) | [PDF](figures/ensemble.pdf) · [PNG](figures/ensemble.png) |

## Reading and validating the results

- `error` is the state infidelity. `tv`, `kl` and `h2` measure total variation, Kullback–Leibler divergence and squared Hellinger distance between the output and target probabilities. The scaled rate is $-\log(\mathcal F)/(nh^6)$.
- In `temperature.csv`, `prob` and `coh` are the linear one-drive rules. `two` is the universal forward pair. `plus` and `minus` include cubic corrections. The adaptive rule selects the smaller sixth-order coefficient. The cost study rescales this rule when necessary to respect the cap.
- In `budget.csv`, select the row by the `objective` column. The infidelity and total variation fits are independent. The three-spin path has vanishing optimal total variation at both depths and is omitted from that ratio. Table I uses this file. The initial resource comparison in Table S2 uses `cost.csv`.
- Regular graph seeds are 7300–7307 and tree seeds are 7500–7507. Each signed and weighted pair shares its support and signs. The control study uses seed `3600 + n` for each graph and temperature. A blank certificate indicates a nonpositive conservative gap bound. Blank global losses in `parent.csv` indicate local contractions.
- The checks replay 3,927 sweep rows, 252 preliminary fits and 1,040 matched schedules. The subdivision estimates use double precision. They do not provide interval-arithmetic guarantees.
- Timings and local optimizer trajectories can vary across environments. In the tested replay the maximum change in the optimized objective was $2.51\times10^{-17}$ for infidelity and $3.36\times10^{-6}$ for total variation. Secondary metrics at fitted angles may change more. The median ratios and improvement counts were stable at the reported precision.
- To verify file integrity before making changes, run `sha256sum -c SHA256SUMS.txt` on Linux or `shasum -a 256 -c SHA256SUMS.txt` on macOS.
