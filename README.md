# Network Coding with Multi-Robot Systems

This repository contains the simulation code for the paper:

**Bringing Network Coding into Multi-Robot Systems: Interplay Study for Autonomous Systems over Wireless Communications**  
Anil Zaher, Kiril Solovey, and Alejandro Cohen  
Accepted to the IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS).

## Overview

This work studies the interaction between network coding and multi-robot systems operating over delayed and lossy wireless communication channels.

The goal is to evaluate how transport-layer communication behavior affects robotic autonomy pipelines. In particular, the simulations examine how packet erasures, communication delay, in-order delivery stalls, and protocol recovery mechanisms influence estimation accuracy and safety-critical decision making.

The paper considers two representative case studies:

1. **Cooperative localization** under delayed and lossy inter-robot communication.
2. **Safety-critical overtaking** under vehicle-to-vehicle packet-delivery deadlines.

The communication mechanisms compared in the simulations include:

- UDP-like best-effort delivery
- Selective Repeat ARQ
- Adaptive Causal Random Linear Network Coding, referred to as AC-RLNC

The AC-RLNC implementation is contained mainly in:

```text
MH_NC/
```

The SR-ARQ implementation is contained mainly in:

```text
SR_ARQ/
```

The main idea of the paper is that communication should not be treated as a black-box layer below the autonomy pipeline. The transport protocol determines when information becomes available to the robot, and this timing can directly affect whether the received information is still useful for estimation or safety-critical decisions.

## Repository structure

```text
network-coding-with-multi-robot-systems/
├── MH_NC/
│   ├── acrlnc_node/
│   ├── Data/
│   ├── docs/
│   ├── examples/
│   ├── net_sim/
│   ├── ns/
│   ├── PastResults/
│   ├── Results/
│   ├── run/
│   ├── utils/
│   ├── __init__.py
│   ├── config.json
│   ├── main.py
│   ├── README.md
│   └── simply_notes.ipynb
│
├── SR_ARQ/
│   ├── __init__.py
│   └── main.py
│
├── ArcOvertakeSim.py
├── KalmanFilter.py
├── KalmanWithDelay.py
├── PlotSimulation.py
├── PlotSimulationLocalization.py
├── PlotStatisticsLocalization.py
├── PlotStatisticsOvertake.py
├── ProtocolBase.py
├── RobotSimulationKalman.py
├── SimulationEnums.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Main scripts

The main scripts used for the simulations and figures are:

| Script | Purpose |
|---|---|
| `PlotSimulationLocalization.py` | Generates the cooperative localization robot-trajectory visualization. |
| `PlotStatisticsLocalization.py` | Generates the statistical results for the cooperative localization scenario. |
| `ArcOvertakeSim.py` | Runs the overtaking simulation and computes the abort-deadline behavior. |
| `PlotStatisticsOvertake.py` | Generates the statistical results for the overtaking scenario. |


## Installation

Create and activate a Python environment, then install the required packages:

```bash
pip install -r requirements.txt
```

## Running the code

Run the scripts from the project root.

Examples:

```bash
python PlotSimulationLocalization.py
python ArcOvertakeSim.py
python PlotStatisticsOvertake.py
python PlotStatisticsLocalization.py
```

Most executable scripts use the standard Python entry point:

```python
if __name__ == "__main__":
    ...
```

For a first run of a protocol simulation, the erasure series should be generated using the erasure-generation logic in:

```text
MH_NC/acrlnc_node/erasure_generator.py
```

The code is already organized to use the generated erasure realizations when running the protocol simulations.

Some scripts include variables similar to:

```python
load_protocol_sim = True
filename = "..."
```

These variables are used for the AC-RLNC protocol simulation.

When `load_protocol_sim` is set to `True`, the script loads already generated AC-RLNC simulation results from:

```text
MH_NC/PastResults/
```

using the selected `filename`.

When `load_protocol_sim` is set to `False`, the script runs a new AC-RLNC protocol simulation and saves the generated output under:

```text
MH_NC/Results/
```

using the selected `filename`.

Before running another AC-RLNC simulation, make sure the selected `filename` does not already correspond to an existing output folder or file under `MH_NC/Results/`. If an output with the same name already exists, the protocol code may raise a warning and stop the run to avoid overwriting existing results.

To run a new simulation, either change the `filename` field near `load_protocol_sim`, move the previous output from `MH_NC/Results/` to `MH_NC/PastResults/`, or delete the old output if it is no longer needed.

## Code attribution

Parts of this repository are based on existing public code and were modified for the experiments in this work.

- The AC-RLNC implementation in `MH_NC/` is based on and modified from:  
  https://github.com/Adinawx/MH_NC/tree/upload_server

- The cooperative localization simulator is based on and modified from:  
  https://github.com/AmitShale/ProjectB

The modifications in this repository adapt these components to the communication/autonomy case studies considered in the paper, including the comparison between transport mechanisms and their impact on localization and overtaking performance.

## Reference

If you use this code, please cite the paper:

```bibtex
@misc{zaher2026bringingnetworkcodingmultirobot,
      title={Bringing Network Coding into Multi-Robot Systems: Interplay Study for Autonomous Systems over Wireless Communications}, 
      author={Anil Zaher and Kiril Solovey and Alejandro Cohen},
      year={2026},
      eprint={2603.17472},
      archivePrefix={arXiv},
      primaryClass={cs.RO},
      url={https://arxiv.org/abs/2603.17472},
      note={Accepted to the IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)}
}
```