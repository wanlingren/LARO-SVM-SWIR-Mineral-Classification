# LARO-SVM for SWIR Mineral Classification

[![Language](https://img.shields.io/badge/Language-MATLAB-orange.svg)](https://www.mathworks.com/products/matlab.html)
[![Platform](https://img.shields.io/badge/Platform-Windows%20%7C%20MATLAB-lightgrey.svg)](https://www.mathworks.com/products/matlab.html)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

This repository contains the MATLAB source code, spectral datasets, benchmark-function experiments, and reproducibility scripts associated with the manuscript:

> **Title:** *Mineral classification from infrared spectra based on an improved artificial rabbit algorithm optimized SVM*  
> **Authors:** *Please update with the final author list*  
> **Affiliation:** *Please update with the final institutional affiliation*  
> **Status:** Submitted / Under Review  

---

## Overview

This repository is provided as a **research compendium** for reproducing the numerical experiments reported in the associated manuscript. The code implements a short-wave infrared (SWIR) spectral mineral-classification framework based on:

- spectral preprocessing and feature enhancement;
- Support Vector Machine (SVM) classification;
- hyperparameter optimization using an improved Artificial Rabbit Optimization algorithm, named **LARO**;
- comparative optimization baselines including **ARO**, **PSO**, and **GWO**;
- benchmark-function experiments for evaluating optimizer performance.

The repository is not intended as a general-purpose mineral-classification software package. Its main purpose is to provide a transparent and reproducible implementation of the proposed **LARO-SVM** method and the experimental cases described in the paper.

---

## Repository Structure & Paper Mapping

The repository is organized around two mineral-classification case studies and one optimizer-benchmark module.

| Directory | Experiment | Paper Mapping | Description |
|:---|:---|:---|:---|
| `/case1_three_class` | Three-class SWIR mineral classification | Main classification experiment / ablation or case study | MATLAB scripts and spectral tables for classifying three mineral classes. |
| `/case2_five_class` | Five-class SWIR mineral classification | Main classification experiment / extended validation | MATLAB scripts and spectral tables for classifying five lithocap-related minerals. |
| `/benchmark_functions` | Benchmark-function optimization | Optimizer comparison / benchmark validation | MATLAB/C++ files and saved results for comparing LARO with ARO, PSO, and GWO on benchmark functions. |

---

## Mineral Classes

### Case 1: Three-class classification

The three-class experiment uses the following SWIR spectral datasets:

- `alunite.xlsx`
- `kaolinite.xlsx`
- `mica.xlsx`

### Case 2: Five-class classification

The five-class experiment uses the following SWIR spectral datasets:

- `明矾石alunite.xlsx`
- `高岭石kaolinite.xlsx`
- `地开石dickite.xlsx`
- `白云母muscovite.xlsx`
- `伊利石illite.xlsx`

These files are placed directly in the corresponding case-study folders so that the experiments can be reproduced without downloading an external dataset.

---

## Main MATLAB Files

### `/case1_three_class`

| File | Purpose |
|:---|:---|
| `main.m` | Main script for the three-class LARO-SVM experiment. |
| `DataPrep.m` | Data loading and preprocessing utility. |
| `LARO.m` | Proposed improved Artificial Rabbit Optimization algorithm. |
| `ARO.m` | Original Artificial Rabbit Optimization baseline. |
| `PSO.m` | Particle Swarm Optimization baseline. |
| `GWO.m` | Grey Wolf Optimizer baseline. |
| `keshihua1.m` | Visualization script for experiment results. |
| `MineralData.mat` | Saved MATLAB data file for the three-class experiment. |

### `/case2_five_class`

| File | Purpose |
|:---|:---|
| `step1_build_dataset_from_5tables.m` | Builds the five-class dataset from the five spectral tables. |
| `step2_preprocess_features_absorption_v2.m` | Performs spectral feature preprocessing/enhancement. |
| `main.m` | Main script for the five-class LARO-SVM experiment. |
| `svm_fitness_fixed.m` | SVM fitness/objective function used by the optimizer. |
| `LARO.m` | Proposed improved Artificial Rabbit Optimization algorithm. |
| `ARO.m` | Original Artificial Rabbit Optimization baseline. |
| `PSO.m` | Particle Swarm Optimization baseline. |
| `GWO.m` | Grey Wolf Optimizer baseline. |
| `keshihua.m`, `keshihua1.m` | Visualization scripts for classification and comparison results. |

### `/benchmark_functions`

| File | Purpose |
|:---|:---|
| `ceshihanshumain.m` | Main script for benchmark-function experiments. |
| `LARO.m` | Proposed optimizer. |
| `ARO.m` | Original Artificial Rabbit Optimization baseline. |
| `PSO.m` | Particle Swarm Optimization baseline. |
| `GWO.m` | Grey Wolf Optimizer baseline. |
| `cec22_test_func.cpp` | CEC2022 benchmark-function source file. |
| `cec22_test_func.mexw64` | Precompiled Windows 64-bit MATLAB MEX file for CEC2022 benchmark functions. |
| `Experiment_Results.mat` | Saved benchmark experiment results. |
| `Final_Experiment_Data_Fast.mat` | Saved processed benchmark data. |
| `Final_Experiment_Data_NoVal_80_20.mat` | Saved train/test benchmark data split. |

---

## How to Reproduce the Results

The experiments can be reproduced using a local MATLAB installation.

---

### 1. Prerequisites

Recommended environment:

- MATLAB R2021a or later
- Windows 64-bit system for the provided `.mexw64` CEC benchmark file
- Statistics and Machine Learning Toolbox
- Signal Processing Toolbox, if spectral smoothing or derivative preprocessing is used
- Microsoft Visual C++ compiler, only if recompiling the CEC benchmark source file is required

To check whether MATLAB can access the required functions, run:

```matlab
ver
which fitcsvm
```

---

### 2. Clone the Repository

```bash
git clone https://github.com/wanlingren/LARO-SVM-SWIR-Mineral-Classification.git
cd LARO-SVM-SWIR-Mineral-Classification
```

Open MATLAB in the repository root and add all folders to the MATLAB path:

```matlab
clear; clc;
addpath(genpath(pwd));
```

---

## Reproducing Case 1: Three-class SWIR Mineral Classification

From the repository root, run:

```matlab
cd case1_three_class
main
```

The script loads the three mineral spectral tables, preprocesses the data, optimizes the SVM model using LARO and baseline optimizers, and reports classification performance.

To regenerate the visualization results, run:

```matlab
keshihua1
```

---

## Reproducing Case 2: Five-class SWIR Mineral Classification

From the repository root, run the scripts in the following order:

```matlab
cd case2_five_class
step1_build_dataset_from_5tables
step2_preprocess_features_absorption_v2
main
```

The first script builds the five-class dataset from the original spectral tables. The second script performs feature preprocessing and enhancement. The `main.m` script then runs the LARO-SVM classification experiment and compares the proposed optimizer with baseline methods.

To regenerate the visualization results, run:

```matlab
keshihua
keshihua1
```

---

## Reproducing Optimizer Benchmark Experiments

From the repository root, run:

```matlab
cd benchmark_functions
ceshihanshumain
```

This module compares the proposed LARO optimizer with ARO, PSO, and GWO on benchmark functions.

### Note on CEC2022 MEX file

The repository includes `cec22_test_func.mexw64`, which is a Windows 64-bit MEX file. If you use Linux, macOS, or a different MATLAB/MEX configuration, you may need to recompile `cec22_test_func.cpp` before running the benchmark-function experiments.

A typical MATLAB compilation command is:

```matlab
mex cec22_test_func.cpp
```

---

## Expected Outputs

Depending on the script, the outputs may include:

- optimized SVM hyperparameters;
- classification accuracy and related performance metrics;
- optimizer convergence curves;
- comparison results among LARO, ARO, PSO, and GWO;
- saved MATLAB result files (`.mat`);
- generated figures from the visualization scripts.

The exact numerical results may vary slightly across MATLAB versions, random seeds, and hardware environments.

---

## Reproducibility Notes

To improve reproducibility:

1. Run the scripts from the corresponding case-study folder.
2. Keep the original folder structure unchanged.
3. Use the provided `.xlsx` spectral datasets unless reproducing the experiments with custom data.
4. Use the same MATLAB version and toolbox configuration where possible.
5. Set a fixed random seed before repeated experiments if exact repeatability is required:

```matlab
rng(1);
```

The manuscript results were obtained under the experimental settings described in the paper. If the spectral tables, data split, preprocessing steps, or optimizer parameters are changed, the final classification results may differ.

---

## Using Custom SWIR Spectral Data

To apply the workflow to new mineral spectra:

1. Prepare each mineral class as an Excel table with the same format as the provided `.xlsx` files.
2. Place the new tables in the corresponding case-study folder.
3. Update the file names and class labels in the dataset-building or data-loading scripts.
4. Run the preprocessing script.
5. Run `main.m` to perform LARO-SVM classification.

For the five-class experiment, the recommended entry point for adapting new data is:

```matlab
step1_build_dataset_from_5tables.m
```

---

## Scope and Limitations

This repository focuses on reproducing the computational experiments of the proposed LARO-SVM method. It does not provide:

- a graphical user interface;
- a packaged MATLAB toolbox;
- automatic hyperparameter configuration for arbitrary datasets;
- guaranteed performance on spectral datasets outside the domain tested in the manuscript.

The benchmark-function module is included to support the optimizer-comparison experiments, while the classification case-study folders support the SWIR mineral-identification experiments.

---

## License

This project is released under the **MIT License**.

Please add a `LICENSE` file to the repository root if it has not already been added. A standard MIT License file is recommended for open academic code repositories.

---

## Citation

If you use this code, the spectral-data processing workflow, or the LARO-SVM method in your research, please cite the associated manuscript:

> **Author(s).** (2026). *Mineral classification from infrared spectra based on an improved artificial rabbit algorithm optimized SVM*. Submitted / Under Review.

The citation information will be updated after publication, including the journal name, volume, pages, and DOI.

---

## Contact

For questions about the code or manuscript, please contact:

**Corresponding author:** *Please update with the corresponding author name*  
**Email:** *Please update with the corresponding author email*  
**GitHub:** [wanlingren](https://github.com/wanlingren)
