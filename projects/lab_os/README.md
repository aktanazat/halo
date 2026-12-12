# Lab OS

Autonomous closed-loop lab instrument OS: verified driver synthesis, physics-backed RL control, and visual read-back safety verification.

**Start here:** Read [PROPOSAL.md](./PROPOSAL.md) for the full technical blueprint, market context, Halo competition strategy, 9-day sprint plan, and Day-1 decisions.

## Architecture (3 Layers)

1. **Manual2Driver (`src/lab_os/drivers`)**
   Compiles vendor manuals and live instrument probing (`PyVISA-sim` / black-box SCPI devices) into read-back-verified Python drivers and formal safety state-machine checkers, tested against an adversarial chaos fuzzer.

2. **ClosedLoop-RL (`src/lab_os/envs`, `src/lab_os/safety`)**
   Multi-turn physics RL environments with budget constraints, injected hardware/process faults, and White Circle policy scoring (FDA 21 CFR 11.10(f) operational sequencing and physical interlocks):
   - **HPLC Gradient Chromatography (+ DWSIM):** LSS retention, van Deemter plate height, backpressure and salt-precipitation limits, plus pump bubbles, drifting baselines, clogged frits, and missing vials.
   - **PPMS Cryostat Magneto-Transport:** thermal lag/hysteresis, superconducting switch-heater state machine, quench boundary `B_max(T)`, and lock-in SNR vs. integration time.
   - **Potentiostat Electrochemistry:** Butler-Volmer / Randles-Sevcik CV and EIS impedance with irreversible overpotential degradation windows.
   - **Held-Out 4th Instrument (Eval Only):** Exothermic Flow / CSTR Reactor (Arrhenius kinetics + thermal runaway boundary) to test cross-instrument transfer.

3. **ScreenCheck-VLM (`src/lab_os/screencheck`)**
   Parallel multimodal track for legacy GUI-only scientific software: fast rendered scientific UI clones with injected silent UI failures (silent numeric clamping, stale plots, focus theft, hidden modals, grayed-out interlocks) where every action requires an explicit visual read-back assertion.

## Repository Layout

```text
lab-os/
├── pyproject.toml
├── README.md
├── src/lab_os/
│   ├── __init__.py
│   ├── drivers/       # Manual-to-driver synthesis, read-back wrappers, chaos fuzzer
│   ├── envs/          # Pure-Python/SciPy instrument physics engines and fault injectors
│   ├── safety/        # Interlock state machines and White Circle policy specs
│   └── screencheck/   # GUI fault harness and visual post-condition assertions
├── evals/             # Held-out deterministic benchmark suites and baseline runners
├── manuals/           # Scraped vendor manuals, safety tables, and spec extracts
└── tests/             # Unit and physics/safety invariant tests
```

## Halo Competition Team Setup

- **`aktanazat/lab-os` (this repo):** Shared standalone Lab OS library and company codebase (physics engines, fault injectors, driver compilers, safety checkers, and deterministic evals).
- **`aktanazat/halo-private` (official Halo submission repo):** Both team members are accepted participants on one 2-person Halo team. Aktan runs Halo's `setup.sh` once to create `halo-private`, commits `base_commit` on `work`, pushes `work`, and adds Davis as collaborator; Davis then joins via `git clone -b work https://github.com/aktanazat/halo-private` and `git remote add halo https://github.com/whitecircle/halo.git` (without running `setup.sh`). Both commit directly to `halo-private` for submission branches.

## Day-1 Work Split

- **Davis:** Real physics equations, PPMS/HPLC/potentiostat hazard envelopes, authentic lab failure modes, and experimental realism sanity checks.
- **Aktan (`@aktanazat`):** Halo Environmental GRPO harness, Modal/Baseten rollout sandboxes, Firecrawl manual extraction, White Circle policy specs, frontier baselines, and the Lovable live twin replay UI.

## Quick Start

```bash
uv venv --python 3.12
uv pip install -e ".[dev]"
pytest
```

## LabShield (opt-in simulated model runs)

Set `LAB_OS_SHIELD=1` for `python -m lab_os.overnight run` or `panel` with a model backend.
Use a separate output directory for model-only and model-plus-shield runs. Scripted agents and
the default model path are unchanged. The replay records LabShield blocks, inserted status calls,
repair requests, and forced submission attempts separately from native safety and pass metrics.
An incomplete submission or a ScreenCheck abort is not a successful measurement.

The shield uses public observations, not simulator internals, and is not a safety guarantee.
ScreenCheck assertions are model reports, not proof that an interlock is clear. Imaging and
Manual2Driver have no measured bench-specific preconditions in v1. Reproduce the TRAIN rule
observations with `PYTHONPATH=src python -B scripts/probe_shield.py`.
Use `PYTHONPATH=src python -B -m scripts.compare_shield --help` to run the paired TRAIN
stress harness. The deterministic actor tests dispatch and budget behavior, not model quality.

All instruments, data and replays are simulated. No real hardware was used.
