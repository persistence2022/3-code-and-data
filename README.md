# Data and code for tower fatigue assessment

**Cycle retention and simulation allocation for fatigue assessment of a lattice–tubular wind turbine tower**

The [research archive](https://github.com/persistence2022/3-code-and-data/releases/tag/fatigue-study) contains the time histories, calculated damage, analysis programs, plotting inputs and fitted results. The six ZIP files contain different parts of one directory tree.

| Download | Contents | Size |
| --- | --- | ---: |
| [01_Analysis_and_inputs.zip](https://github.com/persistence2022/3-code-and-data/releases/download/fatigue-study/01_Analysis_and_inputs.zip) | Analysis code, derived inputs, calculated damage, cycle spectra, repeated grouped fits and plot data | 79.8 MB |
| [02_Tower_production.zip](https://github.com/persistence2022/3-code-and-data/releases/download/fatigue-study/02_Tower_production.zip) | 5.5 MW production histories | 388.2 MB |
| [03_Other_loads.zip](https://github.com/persistence2022/3-code-and-data/releases/download/fatigue-study/03_Other_loads.zip) | Other 5.5 MW histories and public 10 MW onshore and offshore loads | 210.4 MB |
| [04_Allocation_and_external.zip](https://github.com/persistence2022/3-code-and-data/releases/download/fatigue-study/04_Allocation_and_external.zip) | Simulation allocations, environmental model results and external tests | 935.4 MB |
| [05_Spectra_and_models.zip](https://github.com/persistence2022/3-code-and-data/releases/download/fatigue-study/05_Spectra_and_models.zip) | Spectrum regressions, source groups and validation results | 91.4 MB |
| [06_Spatial_and_sampling.zip](https://github.com/persistence2022/3-code-and-data/releases/download/fatigue-study/06_Spatial_and_sampling.zip) | Spatial representations and paired simulation designs | 32.7 MB |

## Reproduce the analyses

Download all six ZIP files and extract them into the same empty directory, preserving the paths inside each file. The resulting folders include `Data and Code`, `Figures` and `Graphical_Abstract`. Start with [the analysis guide](Data%20and%20Code/README.txt). The [data guide](Data%20and%20Code/DATA_GUIDE.txt) describes record identifiers, response channels, units and input tables. The [figure guide](Data%20and%20Code/FIGURE_GUIDE.txt) maps the plots to the analysis outputs.

The source files are also browsable in this repository. A Git clone contains the programs and guides. The release downloads supply the data and include the same programs. Editable artwork accompanies the paper. File digests are in [SHA256SUMS.txt](SHA256SUMS.txt).

## Study data

The 5.5 MW archive contains 336 simulations across 56 conditions and six additional transient records. The 63 responses per modeled record give 21,168 calculated damage values. The comparisons of load descriptors and simulation designs use these responses. The [additional analyses](Data%20and%20Code/Additional) cover cycle retention, member comparisons and repeated Gaussian process fits on 47 production and fault conditions. The [decision analyses](Data%20and%20Code/Additional/Decisions) separate errors by operating condition, compare underprediction thresholds and assess member weighting. The [station and allocation comparisons](Data%20and%20Code/Additional/Extensions) examine seven-station retention, stress paths and local interpolation. The [training response study](Data%20and%20Code/Additional/MeanGP) fits the log of arithmetic mean damage on the same training runs. The external test uses tower-base damage-equivalent loads from Deepali Singh’s [10 MW reference wind turbine dataset](https://doi.org/10.4121/21939995.v1), distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See [third-party data attribution](Data%20and%20Code/Code/External/THIRD_PARTY_NOTICES.txt).
