# IC-AIF

Simulation code and raw results for the paper *Multiagent active inference with leader intent under intermittent communication* (Mingyue Ji, Dan Zhao, Quan Pan).

IC-AIF (intent-conditioned active inference) models the intent of a leader as a tempered prior preference in discrete active inference. A team whose link is down holds the last intent as a volatile hidden state and draws evidence on the current intent from the observed moves of its neighbors. The repository contains the simulator, the compared controllers, the tuning protocol, all test experiments, the distributed co-simulation with quadrotor dynamics, and the scripts that draw Figs. 3 to 7 and print every number quoted in the text. Figs. 1 and 2 are TikZ diagrams whose sources are in `diagrams/`.

## Layout

| Path | Content |
|---|---|
| `icaif/sim.py` | Vectorised simulator: world, Gilbert–Elliott links, leader, teams, vehicle navigation and metrics. Controllers: IC-AIF (`icaif`), Directive (`dc`), Directive with fallback (`dcfb`), C-POMDP (`cpomdp`, `cp_fb=True` for the fallback), discounted fusion (`fusion`) and HRL (`hrl`). |
| `icaif/agents.py` | Per-agent implementation of the same decision layer (`Truth`, the leader class `Commander` and the team class `Unit`); each class holds only the information of its agent. Used by the co-simulation. |
| `icaif/scenario.py` | Scenario geometry, nominal parameters and the selected hyper-parameters (`results/tuned.json`). |
| `icaif/tuning.py` | Equal-budget hyper-parameter selection on validation seeds disjoint from all test seeds. |
| `icaif/hrl.py` | FeUdal-style HRL manager trained with REINFORCE. |
| `icaif/experiments.py` | Test experiments with common random numbers. |
| `icaif/theory_mc.py` | Closed-form numbers of Theorem 1 and Corollary 1, Monte Carlo checks of Theorems 2 and 3. |
| `icaif/linktrace.py` | Measured cellular links of UAV flights (outage when the RSRQ lies below −15 dB at the start of a decision step). |
| `icaif/figures.py` | Figs. 3 to 7 (vector PDF and PNG). |
| `icaif/render_cosim.py` | PyBullet rendering of one co-simulation episode, Fig. 6(a). |
| `icaif/common.py` | Result loaders, paired statistics and the plotting style. |
| `icaif/paper_numbers.py`, `icaif/paper_numbers_extra.py`, `icaif/r11_numbers.py`, `icaif/cosim_numbers.py` | Numbers quoted in the text. |
| `icaif/persistence.py` | Persistence of the leader intent and of its reliability in closed loop (new simulations, about 20 s). |
| `icaif/check_agents.py`, `icaif/check_agents_rates.py` | Per-agent implementation against the vectorised simulator. |
| `cosim/nodes.py` | Distributed decision layer: leader, teams and world as separate processes exchanging UDP datagrams, with a link emulator. |
| `cosim/pbphys.py` | Physical layer in PyBullet: 12 rotor-level quadrotors, geometric controller on SO(3) at 250 Hz, wind with gusts, waypoint tracking and separation. |
| `cosim/campaign.py`, `cosim/equivalence.py` | Co-simulation campaign, and distributed against in-process agents without physics. |
| `diagrams/` | TikZ sources of Fig. 1 (`fig_framework.tex`) and Fig. 2 (`fig_genmodel.tex`); compile each with `pdflatex`. |
| `results/` | Raw results of every experiment (`*.json`, `*_raw.npz`), tuning records and the co-simulation logs (`results/cosim/`). |

## Requirements

Python 3.10 or later with the packages in `requirements.txt`. PyBullet is needed only for the co-simulation and for the rendering in Fig. 6(a); openpyxl only for reading the measured-link spreadsheet.

```bash
pip install -r requirements.txt
```

## Figures and numbers from the saved results

Run from the repository root. The figures go to `figures/` (set `ICAIF_FIGDIR` to change this) and take well under a minute.

```bash
python -m icaif.figures                 # all figures, or name them: scenario theory results engineering links
python -m icaif.theory_mc numbers       # Theorem 1 and Corollary 1
python -m icaif.paper_numbers
python -m icaif.paper_numbers_extra
python -m icaif.cosim_numbers
python -m icaif.r11_numbers
python -m icaif.persistence            # runs 2 x 4000 episodes
```

| Figure | Command | Results used |
|---|---|---|
| Fig. 3 | `python -m icaif.figures scenario` | `expG_traj_*.npz` |
| Fig. 4 | `python -m icaif.figures theory` | `theory.json`, `theory_shared.json`, `expG.json` |
| Fig. 5 | `python -m icaif.figures results` | `expI.json`, `expC.json`, `expS.json`, `expM.json` |
| Fig. 6 | `python -m icaif.figures engineering` | `cosim/` |
| Fig. 7 | `python -m icaif.figures links` | `linktrace.npz`, `expLT.json` |

## Full reproduction

Every batch seed depends only on the environmental condition and the replicate index, so all controllers and all swept parameter values face identical target trajectories, hazards, outages and sensor noise. `ICAIF_PROCS` sets the number of worker processes (default 2).

```bash
# hyper-parameters on validation seeds
python -m icaif.tuning stage1 stage2 stage3 stage3_extend final_check holding_rules
python -m icaif.experiments select_holding train_hrl_baseline
# analysis
python -m icaif.theory_mc
# test experiments
python -m icaif.experiments C H D G DOM MSG R I RANGE S A B M E NBX LBAR timing
# measured cellular links: download UAVCellularDataset_Suburban.xlsx first
python -m icaif.linktrace UAVCellularDataset_Suburban.xlsx
python -m icaif.experiments LT LTGE LTTHR
# distributed co-simulation with emulated latency (two workers, 30 seeds per condition)
python -m cosim.campaign 0 IC-AIF,Fusion,C-POMDP-FB,Directive-FB blackout:1000:1015 nominal:2000:2015 severe:3000:3015
python -m cosim.campaign 1 IC-AIF,Fusion,C-POMDP-FB,Directive-FB blackout:1015:1030 nominal:2015:2030 severe:3015:3030
python -m cosim.equivalence
# figures and numbers
python -m icaif.figures
python -m icaif.paper_numbers && python -m icaif.paper_numbers_extra && python -m icaif.cosim_numbers && python -m icaif.r11_numbers && python -m icaif.persistence
```

## Data

The measured links come from the public UAV cellular dataset of a suburban LTE network by Behjati et al., Sensors 22(15):5522, 2022, available at https://github.com/Mehranbjt/UAVCellularDataset_Suburban. We thank the authors for making these measurements available.
