<p align="center">
  <img src="assets/banner.png" alt="TcMark. Why some metals couple strongly, and how to tell before the phonons are calculated. 8,166 metals; 216 phonon calculations reduced to 24; 15 of 18 compounds with Tc of at least 10 K retained." width="100%">
</p>

<p align="center">
  <a href="LICENSE"><img alt="Code: PolyForm Noncommercial 1.0.0" src="https://img.shields.io/badge/code-PolyForm%20Noncommercial-257de0"></a>
  <a href="LICENSE-DATA"><img alt="Data: CC BY-NC 4.0" src="https://img.shields.io/badge/data-CC%20BY--NC%204.0-257de0"></a>
  <img alt="Python 3.12+" src="https://img.shields.io/badge/python-3.12%2B-257de0">
  <img alt="Reproduction: 0 differences" src="https://img.shields.io/badge/reproduction-0%20differences-0aac23">
</p>

# TcMark

[Overview](#overview) · [Main results](#main-results) · [Applications](#applications) · [Installation](#installation) · [Usage](#usage) · [Reproducibility](#reproducibility) · [Data](#data) · [Limitations](#limitations) · [Citation](#citation)

## Overview

The transition temperature $T_c$ of a conventional superconductor depends primarily on the electron–phonon coupling constant λ. First-principles calculations have provided λ for thousands of metals, but the value alone does not reveal its origin. Lead and niobium illustrate the difficulty:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/pair-dark.png">
  <img alt="Lead and niobium: coupling constant 1.05 and 1.11, scattering 2.0 and 7.8 eV per square angstrom, stiffness 1.9 and 7.0 eV per square angstrom, temperature scale 13 and 40 K" src="assets/pair-light.png">
</picture>

The coupling constants are almost equal, 1.05 and 1.11. In lead the electrons are scattered weakly and the lattice is soft. In niobium the scattering is four times as strong, and the bonds are nearly four times as stiff. The two effects cancel in λ but not in the attainable temperature: the temperature scale $T_c^{\max}$, set by the scattering strength and the atomic mass, is three times as high in niobium.

TcMark resolves the published Eliashberg functions of **8,166 metals** into the scattering strength η and the stiffness of the bonds Φ, and determines whether each of them is inherited from the elements, governed by the filling of the d band or characteristic of the crystal structure. The inherited part can be transferred to compounds that have not been calculated. It yields criteria that restrict a search for superconductors to a small fraction of the compounds before any phonon calculation is performed.

## Main results

### 1. Scattering strength and stiffness are transferable, the coupling constant is not

Elemental contributions determined from one set of compounds reproduce the scattering strength (r = 0.71) and the stiffness (r = 0.89) of 556 compounds of an independent set, but not their coupling constant (r = 0.20). Transferable rules therefore have to be formulated for the two factors and not for λ, which is a collective property of the compound.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/transfer-dark.png">
  <img alt="Three scatter plots of first-principles values against values expected from the elements: scattering strength r = 0.71, bond stiffness r = 0.89, coupling constant r = 0.20" src="assets/transfer-light.png">
</picture>

### 2. Strong scattering is accompanied by a softer lattice

The electronic states responsible for the scattering also screen the forces between the atoms. In units of the d-bond strength $W_d/d^2$, the stiffness decreases on average with increasing scattering strength, so that both factors enhance λ. The relation persists among 832 compounds of equal composition and different structure, which excludes differences between the elements as its origin. It describes an average trend (r = −0.39 for all compounds, −0.58 at equal composition), from which individual compounds deviate.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/restoring-dark.png">
  <img alt="Left: bond stiffness against scattering strength of 2,016 transition-metal compounds with a falling line. Right: the same for changes between 832 compounds of equal composition, slope -0.60" src="assets/restoring-light.png">
</picture>

### 3. The Matthias rule depends on the chemical distance of the constituent metals

In bcc-derived compounds the coupling is weakest near six valence electrons per atom. Beyond this minimum it recovers strongly if the metals belong to neighboring groups of the periodic table and share a common d band. If the metals come from distant groups, their d levels lie at different energies and the recovery is considerably weaker. The electron count is thus a reliable guide only in combination with the choice of the metals.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/matthias-dark.png">
  <img alt="Median coupling constant against valence electrons per atom for metals of neighboring and of distant groups" src="assets/matthias-light.png">
</picture>

### 4. Stronger bonds raise the temperature scale but not the coupling

At equal shape of the d band, a stronger bond enhances the scattering and stiffens the lattice at least to the same degree. The coupling constant does not increase noticeably in either of the two sets of compounds examined, and decreases in one of them. The benefit of strong bonds, as found in carbides, nitrides and borides, lies in the higher temperature scale.

## Applications

**Selection of compounds before phonon calculations.** The composition alone determines an estimate of the temperature scale. Among 1,485 compounds from chemical systems that were not used in its derivation, a lower bound of 25 K excludes 64% and retains 43 of the 49 compounds with a calculated $T_c$ of at least 10 K. In combination with the shape of the electronic band, 216 transition-metal compounds are reduced to 24, which include 15 of the 18 compounds with $T_c$ of at least 10 K.

**Guidance for the design of materials.** The effect of a chemical or structural change on both quantities is summarized as follows:

| Change | Coupling constant λ | Temperature scale $T_c^{\max}$ | Realization |
|---|---|---|---|
| Stronger bonds | no noticeable increase | increases | d metals near half filling; covalent sublattices of B, C or N |
| Lighter atoms | unchanged | increases | B, C, N or H as partner of a d metal |
| Fermi level in a peak instead of the minimum of the d band | increases | increases | Nb or Mo–Re instead of Mo |
| Metals from distant instead of neighboring groups | decreases | decreases | Zr–Rh instead of Mo–Re |

**Reference data for models and descriptors.** Five published data sets, calculated with different pseudopotentials and distributed in different formats, are reduced to common definitions. Duplicate structures are removed, and spectra that disagree with their tabulated values are rejected. New descriptors and models can be tested on the resulting tables directly.

## Installation

Python 3.12 or later is required. From the root directory of the repository:

```bash
python -m pip install -e .
```

The tables and the verification programs require only numpy and pandas. The tests are installed and run with

```bash
python -m pip install -e ".[test]"
python -m pytest tests
```

## Usage

### Temperature scale of a composition

The temperature scale is the geometric mean of the constants of the elements, weighted with the atomic fractions (Table 9 of the paper):

```python
import pandas as pd
from math import prod

t = pd.read_csv("results/element_scale.csv", index_col="element").t_K

def temperature_scale(**atoms):
    n = sum(atoms.values())
    return prod(t[el] ** (x / n) for el, x in atoms.items())

temperature_scale(Nb=1, C=1)    # 63.8 K, above the bound of 25 K
temperature_scale(Nb=3, Sn=1)   # 27.2 K, above the bound
temperature_scale(Pb=1, Bi=1)   # 18.9 K, excluded
```

### Factors of the coupling constant

```python
m = pd.read_csv("results/compounds.csv.gz")
m[m.formula.isin(["Pb", "Nb"])][["formula", "lam", "eta", "Phi_eff", "tc", "tc_max"]]
```

### Verification of the published values

```bash
python check_tables.py results   # main statistics, recomputed from the tables
python check_dfpt.py             # Table 2 and Appendix A, recomputed from the electron-phonon matrices
```

Each recomputed value is printed together with the published one. Both programs end with `differences: 0`.

## Reproducibility

The complete analysis starts from the published spectra and produces all tables and the 13 figures of the paper. In a newly created environment it reproduced every value in the 22 result files. The run takes about six minutes on 16 cores.

```mermaid
flowchart LR
    A["Published spectra<br/>5 data sets"] -->|ephdb| B["Merged set<br/>8,166 distinct metals"]
    B -->|epmech| C["Factors<br/>η, Φ, λ, Tc"]
    C --> D["Tables and numbers<br/>results/"]
    C --> E["Figures 1 to 13"]
    F["Matrices of Appendix A<br/>dfpt/"] -->|check_dfpt.py| D
    D -->|check_tables.py<br/>compare_results.py| G["differences: 0"]
```

The published spectra are not redistributed here. They are available from the original sources:

| Data | Source | Location under `$RAW` |
|---|---|---|
| BEE-NET (spectra of Cerqueira et al.) | Hugging Face data set of the BEE-NET project; source data: Materials Cloud 3kbt5-r3n56 | `beenet_hf/` |
| BETE-NET | github.com/henniggroup/BETE-NET | `bete_net/` |
| Bercx et al. | Materials Cloud 0kqen-w8h90, extracted with `ephdb/fetch_bercx.py` | `bercx_mc/` |
| JARVIS-DFT | figshare 21370572 and the two-dimensional set of the same project | `jarvis_figshare/` |
| 3DSC | `3DSC_MP.csv`, version generated on 2022-06-20 | `3dsc_mp/` |
| SuperCon | MDR data sheet of 2024-03-22, `SuperCon_MTG.csv`, SuperCon2 v22.12.03 | `supercon_datasheet/`, `supercon_mtg/`, `supercon2/` |

The exact file names are listed in `ephdb/build.py`, `epmech/analyze.py` and `epmech/candidates.py`. With these files in place,

```
pip install -e .
RAW=/path/to/raw bash reproduce.sh out
```

rebuilds the merged set of spectra, repeats the analysis, draws the figures into `out/figures` and compares every table and number with `results/` (about six minutes on 16 cores). Duplicate structures are determined anew; the program stops if entries are missing or if structures that are distinct in the paper were merged, and otherwise adopts the published identifiers, so that the order of the rows, and with it the resampling, is the same. The d-band widths in `results/dwidth.csv` were calculated with `epmech/dwidth.py`, which needs Quantum ESPRESSO and the PseudoDojo pseudopotentials; `reproduce.sh` uses the stored values.

## Data

### Contents of the repository

| Path | Content |
|---|---|
| `results/` | tables behind the figures and every number quoted in the text |
| `dfpt/` | dynamical matrices (`ph.dyn*`) and electron–phonon matrices (`a2Fq2r.*`) of Appendix A, from Quantum ESPRESSO |
| `epmech/` | analysis programs |
| `ephdb/` | reading, merging and duplicate removal of the published spectra |
| `inputs/` | chemical family and structure identifier of every entry; transition temperatures transcribed from Roberts (1976) |
| `tests/` | tests of both packages |
| `check_tables.py`, `check_dfpt.py` | the two quick checks |
| `reproduce.sh`, `compare_results.py` | complete analysis and its comparison with `results/`, value by value |
| `assets/` | images of this page and the program that draws them from `results/` |
| `MANIFEST.csv` | size and SHA-256 of every file |

### Correspondence with the paper

The numbers of tables, figures and sections refer to the preprint.

| Paper | File in `results/` |
|---|---|
| Table 1 | `flow.csv` |
| Table 2, Appendix A | `partition_check.json`, `partition_convergence.json` |
| Table 4 | `analysis_table.csv.gz`, `band_shape.csv`; values in `controls_claims.json` |
| Table 5, Fig. 11 | `claims.json` (keys `case_*`) |
| Table 7 | `candidates.csv` |
| Table 8, Figs. 3 and 4 | `element_table.csv`, `dwidth.csv` |
| Table 9 | `element_scale.csv` |
| Figs. 1 and 6 | `band_dos.csv`, `binary_band.csv` |
| Fig. 2 | `analysis_table.csv.gz` (`transfer_set` = train, test) |
| Fig. 5 | `band_shape.csv` |
| Fig. 7 | `analysis_table.csv.gz` |
| Fig. 8 | `matthias.csv` |
| Figs. 9, 10 and 13 | `compounds.csv.gz`, `analysis_table.csv.gz` |
| Fig. 12 | `experiment.csv`, `experiment_mu.csv` |
| Section 4.5, substitutions | `substitution_pairs.csv.gz` |
| Numbers in the text | `*_claims.json` |

<details>
<summary><b>Definition of columns and units</b></summary>

Frequencies are in meV, temperatures in K, `W` and `K` in meV², `eta`, `Phi` and `Phi_eff` in eV/Å², bond scales in eV/Å². Entries are identified by `source:identifier`, with the sources `beenet_hf` (Cerqueira et al. / BEE-NET), `bete_net`, `bercx_qe`, `jarvis_3d` and `jarvis_2d`.

**`compounds.csv.gz`**, one row per distinct structure: `lam` coupling constant, `wlog` logarithmic average frequency, `w2` root mean square frequency, `W` pairing strength λ⟨ω²⟩, `K` average mass times ⟨ω²⟩, `eta` Hopfield parameter, `Phi_eff` effective force constant η/λ, `tc` solution of the Eliashberg equations for μ\* = 0.10 (empty where the Allen–Dynes value is below 0.3 K and the equations were not solved), `tc_max` temperature scale, `r` = `tc`/`tc_max`.

**`analysis_table.csv.gz`**, one row per compound with atom-projected phonon spectra: the quantities above and `Phi` on-site force constant, `lat` class of the lattice, `electrons` valence electrons per atom, `group_difference` and `group_variance` of the group numbers, `S` bond scale (`Sv`, `Sn`: at the actual volume and nearest-neighbor distance), `stratum` lattice and electron count, `system` chemical system, `cv_fold` fold of the cross-validation, `transfer_set` role in the transferability test.

**`band_shape.csv`**, compounds with a known density of states: `N` density of states at the Fermi level, `Wd` d-band width, `NW` their product. In the set `bercx`, `eta` and `stiffness` are average mass times `W` and average mass times ⟨ω²⟩; in the set `bete` they are η and Φ.

**`experiment_mu.csv`**: `tx` measured and `tc_all` calculated transition temperature (0: below 0.01 K), `mu_ad` effective pseudopotential from the inversion of the Allen–Dynes formula, negative values retained.

</details>

## Limitations

- The temperature scale is a criterion for exclusion and not a prediction of $T_c$. About one in twelve of the retained compounds reaches 10 K. For MgB₂ the estimate from the composition is 56 K, compared with 118 K from the full spectrum.
- The bound on the temperature scale was tested on independent compounds. The threshold of the band shape was chosen as the upper fifth of the tested set and requires independent confirmation.
- All values are derived from published harmonic calculations for conventional, phonon-mediated superconductors, with μ\* = 0.10 for $T_c$. The calculated $T_c$ is systematically too high for compounds of V, Cr, Mn, Fe, Co and Ni, which are not included in the tests of the criteria.

## Citation

The repository accompanies the paper

> *A study of transferable factors and bond-scale compensation in the electron–phonon coupling of metals* (2026). Preprint: [doi.org/10.5281/zenodo.25785448](https://doi.org/10.5281/zenodo.25785448).

The author list is given at this address. An archived copy of the repository is available at [doi.org/10.5281/zenodo.25787466](https://doi.org/10.5281/zenodo.25787466); its entry is contained in [`CITATION.cff`](CITATION.cff). Please cite the paper, the archived copy and the original sources of the spectra.

## License

Use for research, teaching and other noncommercial purposes is permitted. Programs are distributed under the [PolyForm Noncommercial License 1.0.0](LICENSE); data, images and documentation under [CC BY-NC 4.0](LICENSE-DATA). Commercial use requires separate permission. The text, tables and figures of the paper are not covered by these licenses.
