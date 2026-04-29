decarb_rl/                          ← root repo
│
├── README.md
├── pyproject.toml                  ← modern packaging (replaces setup.py)
├── requirements.txt                ← pinned deps (gymnasium, sb3, neuralforecast…)
├── .env.example                    ← WANDB_API_KEY, MLFLOW_URI etc.
├── .gitignore
│
├── configs/                        ← all hyperparams live HERE, not in code
│   ├── env.yaml                    ← facilities, budget, tech table, targets
│   ├── agent_ppo.yaml              ← lr, clip_range, n_steps, CVaR alpha
│   ├── agent_sac.yaml
│   └── experiment.yaml             ← scenario name, seed, horizon
│
├── decarb_rl/                      ← installable package (`pip install -e .`)
│   ├── __init__.py
│   │
│   ├── data/                       ← static inputs & interfaces (Paper 1/2 contract)
│   │   ├── __init__.py
│   │   ├── schemas.py              ← Pydantic: ForecastBundle, InterventionPlan
│   │   ├── facility_registry.py    ← 20 facilities, clusters, risk tiers, targets
│   │   └── technology_table.py     ← costs €/tCO₂, max penetration, lead times
│   │
│   ├── world_model/                ← N-HiTS as simulator ("transition function")
│   │   ├── __init__.py
│   │   ├── nhits_wrapper.py        ← loads trained N-HiTS, returns (median, Q10, Q90)
│   │   ├── emission_dynamics.py    ← step(): apply abatement, add forecast noise
│   │   └── scenario_factory.py     ← builds BAU / Adverse / Favorable trajectories
│   │
│   ├── env/                        ← Gymnasium environment (the core artifact)
│   │   ├── __init__.py
│   │   ├── decarb_env.py           ← DecarbEnv(gym.Env): reset(), step(), render()
│   │   ├── state_encoder.py        ← raw state dict → flat np.array for RL policy
│   │   ├── action_decoder.py       ← policy output → InterventionPlan (+ projection)
│   │   ├── reward.py               ← 4-term reward: ΔP(target) − CAPEX − CVaR − slack
│   │   └── constraints.py          ← budget ledger, lead-time tracker, penetration caps
│   │
│   ├── agents/                     ← RL algorithms
│   │   ├── __init__.py
│   │   ├── base_agent.py           ← abstract train() / predict() interface
│   │   ├── constrained_ppo.py      ← PPO + Lagrangian multiplier for budget constraint
│   │   └── sac_agent.py            ← SAC variant (entropy = natural uncertainty handling)
│   │
│   ├── baselines/                  ← everything the RL must beat
│   │   ├── __init__.py
│   │   ├── static_lp.py            ← Paper 2 LP replicated exactly (pulp/scipy)
│   │   ├── random_agent.py         ← lower bound
│   │   └── greedy_agent.py         ← always allocate to highest-gap facility
│   │
│   ├── evaluation/                 ← metrics, scenario runners, comparison tables
│   │   ├── __init__.py
│   │   ├── metrics.py              ← p_target_met(), cvar_emissions(), capex_efficiency()
│   │   ├── scenario_runner.py      ← runs N episodes under a given scenario
│   │   └── comparator.py          ← generates RL vs LP comparison DataFrame
│   │
│   ├── utils/
│   │   ├── __init__.py
│   │   ├── logging.py              ← WandB / MLflow unified wrapper
│   │   ├── seeding.py              ← reproducible seeds across numpy/torch/gym
│   │   └── plotting.py             ← matplotlib/plotly figure helpers for paper
│   │
│   └── dashboard/
│       ├── __init__.py
│       └── app.py                  ← Streamlit: live episode replay + comparison viz
│
├── scripts/                        ← CLI entry points (called from terminal)
│   ├── train.py                    ← python scripts/train.py --config configs/agent_ppo.yaml
│   ├── evaluate.py                 ← loads checkpoint, runs all 3 scenarios
│   ├── run_scenarios.py            ← BAU / Adverse / Favorable batch run
│   └── make_paper_figures.py       ← generates every figure for the paper
│
├── notebooks/                      ← exploration & paper-writing support
│   ├── 01_env_sanity_check.ipynb   ← step through env manually, check reward
│   ├── 02_nhits_integration.ipynb  ← verify world model outputs
│   ├── 03_training_curves.ipynb    ← reward/loss/constraint curves
│   └── 04_paper_figures.ipynb      ← final reproducible figure generation
│
├── tests/                          ← pytest unit tests
│   ├── test_env.py                 ← step(), reset(), action masking
│   ├── test_reward.py              ← each reward term in isolation
│   ├── test_constraints.py         ← budget depletion, lead times, penetration caps
│   ├── test_baselines.py           ← LP solution is feasible & deterministic
│   └── test_schemas.py             ← Pydantic contract with Paper 1/2 outputs
│
└── outputs/                        ← gitignored, generated at runtime
    ├── checkpoints/                ← SB3 model.zip files
    ├── results/                    ← CSV scenario comparison tables
    └── figures/                    ← PNG/PDF for paper