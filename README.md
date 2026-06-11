# Physics-Informed Machine Learning Framework for Tyre-Wear Prediction and Urban Traffic Optimisation

This repository contains the computational framework developed as part of an MEng Design Engineering thesis at Imperial College London investigating tyre-wear-related non-exhaust emissions using traffic simulation, physics-based modelling, machine learning, and reinforcement learning.

The framework combines microscopic traffic simulation, tyre abrasion modelling, surrogate machine learning, interpretable validation techniques, urban policy analysis, and traffic-signal optimisation to investigate how traffic behaviour influences tyre-wear-related friction work across urban road networks.

---

# Methodology Pipeline

```text
SUMO Traffic Simulation
          ↓
Trajectory Segmentation
          ↓
LEON-T Physics Model
          ↓
Friction Work Labels
          ↓
Machine Learning Surrogate
          ↓
Validation & Interpretability
          ↓
Policy Analysis
          ↓
Reinforcement Learning
```

---

# Key Features

* SUMO/TraCI urban traffic simulation
* Physics-based tyre abrasion modelling (LEON-T)
* CatBoost, XGBoost, and MLP surrogate models
* Leave-One-Vehicle-Out (LOVO) validation
* SHAP and ALE interpretability analysis
* Feature-ablation studies
* Physics-consistency validation
* Urban policy scenario analysis
* Multi-agent reinforcement learning for traffic control

---

# Repository Structure

```text
tyre-wear-ml-framework/
│
├── external/
│   └── leon_t_model/
│       ├── data/
│       │   └── Tyre_conversion.xlsx
│       ├── notebooks/
│       │   └── Estimating_abr_coef_SIML.Rmd
│       └── R/
│           ├── Base functions.R
│           ├── SIML_dataprep.R
│           ├── SIML_force.R
│           ├── SIML_slip.R
│           └── Tyrelabel_conversion.R
│
├── figures/
│   ├── methodology/
│   ├── model_validation_plots/
│   ├── policy_plots/
│   └── rl_learning_plots/
│
├── model_training/
│   ├── train_models.py
│   └── datasets/
│
├── model_validation/
│   ├── ale_analysis.py
│   ├── feature_ablation_analysis.py
│   ├── lovo_physics_validation.py
│   ├── lovo_validation.py
│   ├── physical_consistency_checks.py
│   ├── shap_analysis.py
│   └── vehicle_fingerprints_analysis.py
│
├── policy_analysis/
│   ├── fleet_composition_scenarios.py
│   ├── heavy_vehicle_share_scenarios.py
│   ├── run_policy_scenarios.py
│   ├── scenario_common.py
│   └── speed_cap_scenarios.py
│
├── reinforcement_learning/
│   ├── compare_reward_objectives.py
│   ├── rl_environment.py
│   ├── train_ppo_agent.py
│   └── tyre_reward_function.py
│
├── sumo_simulations/
│   ├── run_sumo_pipeline.py
│   ├── driver_behaviour/
│   └── sample_outputs/
│
├── requirements.txt
├── LICENSE
└── README.md
```

---

# Core Components

## 1. Traffic Simulation

Urban trajectories are generated using SUMO (Simulation of Urban MObility), TraCI, and the Ingolstadt Traffic Scenario for SUMO (InTAS).

The simulation pipeline:

* samples calibrated driver personalities,
* generates realistic urban routes,
* segments trajectories into manoeuvre sectors,
* computes geometric and kinematic descriptors,
* exports physics-ready trajectory datasets.

---

## 2. Physics-Based Tyre Abrasion Modelling

Trajectory data is processed using a modified implementation of the LEON-T tyre abrasion model to estimate tyre-road friction work.

The repository includes only the components of the LEON-T workflow required for friction-work label generation.

The LEON-T methodology was originally developed by:

> Meesters, J. and Quik, J.T.K. (2023).
> *Updated Emission Model for Local and EU Scale*.
> Deliverable 3.4, LEON-T Project.

---

## 3. Machine Learning Surrogate Models

Three surrogate modelling approaches were evaluated:

* CatBoost
* XGBoost
* Multi-Layer Perceptron (MLP)

The final Friction Work Prediction (FWP) model uses CatBoost due to its strong predictive performance, robustness under LOVO validation, and ability to handle heterogeneous feature types.

### Model Performance

| Model    | R²    | RMSE (kJ) |
| -------- | ----- | --------- |
| MLP      | 0.994 | 1.60      |
| CatBoost | 0.989 | 2.23      |
| XGBoost  | 0.980 | 3.04      |

---

## 4. Validation and Interpretability

The repository includes:

* Leave-One-Vehicle-Out (LOVO) validation
* Physics-only validation
* Feature-ablation studies
* SHAP analysis
* ALE analysis
* Residual diagnostics
* Physical consistency checks

These experiments evaluate whether the models learn physically meaningful tyre-wear relationships rather than memorising synthetic artefacts.

---

## 5. Policy Scenario Analysis

The trained FWP model is used to evaluate:

* speed-limit policies,
* fleet-composition changes,
* heavy-vehicle penetration scenarios.

The framework analyses how urban geometry and transient driving behaviour influence tyre-wear generation across different road-sector types.

---

## 6. Reinforcement Learning Traffic Control

The reinforcement-learning framework is built using:

* SUMO-RL
* RLlib
* PPO (Proximal Policy Optimisation)
* PettingZoo
* SuperSuit
* RESCO traffic-signal-control benchmarks

The implementation extends SUMO-RL to support tyre-wear-oriented reward functions and friction-work tracking within multi-agent traffic-signal-control environments.

Implemented reward objectives include:

* friction-work minimisation,
* acceleration minimisation,
* deceleration minimisation,
* stop-start suppression.

Experiments on the RESCO Ingolstadt7 network demonstrate that smoother traffic flow and reduced transient braking behaviour can reduce predicted tyre-wear-related friction work.

---

# Dataset

The generated dataset contains:

* approximately 220,000 labelled road sectors,
* 35 engineered predictor variables,
* trajectory-derived kinematic features,
* road-geometry descriptors,
* physics-generated friction-work labels.

Large raw simulation outputs and intermediate datasets are omitted from this repository due to size constraints.

Sample outputs are provided for reproducibility and reference.

---

# Installation

```bash
git clone https://github.com/yourusername/tyre-wear-ml-framework.git
cd tyre-wear-ml-framework
pip install -r requirements.txt
```

---

# Dependencies

Key libraries include:

* SUMO
* TraCI
* pandas
* numpy
* scipy
* scikit-learn
* catboost
* xgboost
* shap
* matplotlib
* ray[rllib]
* pettingzoo
* supersuit
* sumo-rl

---

# Limitations

The machine-learning models predict outputs generated by the LEON-T friction-work model rather than directly measured tyre wear. The framework should therefore be interpreted as a scalable surrogate of a validated physics-based tyre-abrasion model rather than a direct predictor of real-world particulate emissions.

Future work should include calibration and validation against experimental tyre-wear measurements.

---

# Citation

```bibtex
@mastersthesis{haji2026tyrewear,
  author = {Haji-Ioannou, Erietta},
  title = {Physics-Informed Machine Learning Framework for Tyre-Wear Prediction and Urban Traffic Optimisation},
  school = {Imperial College London},
  year = {2026}
}
```

---

# Acknowledgements

This repository builds upon several open-source tools, datasets, and research projects that enabled the development of the framework presented in this thesis.

### LEON-T Tyre Abrasion Model

The friction-work labels used throughout this project are generated using a modified implementation of the LEON-T tyre abrasion modelling framework developed by:

> Meesters, J. and Quik, J.T.K. (2023). *Updated Emission Model for Local and EU Scale*. Deliverable 3.4, LEON-T Project.

Only the components required for friction-work estimation and integration with the simulation pipeline are included in this repository.

The LEON-T project received funding from the European Union's Horizon 2020 Research and Innovation Programme under Grant Agreement No. 955397.

### Traffic Simulation

Urban traffic trajectories were generated using:

* SUMO (Simulation of Urban MObility)
* TraCI (Traffic Control Interface)
* The Ingolstadt Traffic Scenario for SUMO (InTAS)

The InTAS scenario provides a realistic urban traffic network based on traffic measurements collected in Ingolstadt, Germany, including road geometry, traffic-light infrastructure, parking systems, and public-transport routes.

### Reinforcement Learning

The reinforcement-learning experiments build upon the SUMO-RL framework and the RESCO benchmark suite.

Traffic-signal control experiments were performed on the Ingolstadt7 benchmark network distributed as part of RESCO and SUMO-RL.

The RL implementation presented in this repository extends the original framework with custom tyre-wear-oriented reward functions based on predicted friction work.

---

# References

### LEON-T

Meesters, J. and Quik, J.T.K. (2023). *Updated Emission Model for Local and EU Scale*. Deliverable 3.4, LEON-T Project.

### SUMO

Lopez, P.A., Behrisch, M., Bieker-Walz, L., Erdmann, J., Flötteröd, Y.-P., Hilbrich, R., Lücken, L., Rummel, J., Wagner, P. and Wießner, E. (2018). *Microscopic Traffic Simulation using SUMO*. IEEE Intelligent Transportation Systems Conference (ITSC).

### SUMO-RL

Alegre, L.N., Bazzan, A.L.C., de Oliveira, D. and da Silva, B.C. (2021). *SUMO-RL: Reinforcement Learning Environments for Traffic Signal Control*.

### RESCO

Ault, J. and Sharon, G. (2021). *Reinforcement Learning Benchmarks for Traffic Signal Control (RESCO)*.

### InTAS

Lobo, S. et al. *Ingolstadt Traffic Scenario (InTAS)*. Open-source SUMO traffic scenario based on real-world traffic measurements collected in Ingolstadt, Germany.

