# Three-Primitive Reasoning

Minimal, self-contained experiments exploring how goal-directed reasoning can emerge from **three primitives** instead of brute-force search or hardcoded domain rules:

1. **Boundary (#1):** Spot contradictions and isolate what blocks an action from working (e.g., prediction surprises, `VALID` vs. `INVALID` state diffs, or mental counterfactual flips).
2. **Persistence (#2):** Hold a goal/subgoal stack, remember discovered boundaries and world-model weights across resets, and reorder goals when a subgoal clobbers an already-achieved target (Sussman Anomaly).
3. **Probing (#3):** Act directly on the environment to test hypotheses, unlock hidden actions, and collect informative transitions when knowledge is missing.

## Experiment Progression

Each script removes one more crutch from the solver until neither the physics, nor the action labels, nor the lock structure is given in advance:

1. **`test_reasoning_blocks.py`** *(Stage 1 — Blocks World v1, pure Python)*: Solves Sussman Anomaly (3 blocks) and 12-block scrambled towers with zero hardcoded Blocks World rules, using counterfactual state probing to isolate blockers.
2. **`test_reasoning_blocks_v2.py`** *(Stage 2 — Strict Black-Box Blocks World, pure Python)*: **Removes god-mode state editing.** The environment keeps its state private (`get_state()`, `step()`, `reset()`); the core discovers blocker boundaries purely by diffing states across real physical moves.
3. **`test_reasoning_opaque.py`** *(Stage 3 — Opaque Vault, pure Python)*: **Removes 1-to-1 action-to-goal mappings.** Actions are shuffled integer IDs (`0..2N-1`) with hidden effects and hidden single-switch preconditions discovered via probing and state diffs.
4. **`test_reasoning_neural.py`** *(Stage 4 — Compound 2-Switch Vault, Python + PyTorch)*: **Removes hand-written single-switch rule templates.** Replaces the symbolic precondition template with a tiny PyTorch MLP world model (**5,574 params** on Stage 1; **6,859 params** on Stage 2) that learns online from contradictions and runs **mental "what-if" simulations** via input-gradient saliency to discover compound 2-switch `AND` locks without touching the real environment.

## Benchmark Results

Results on the **Compound 2-Switch Opaque Vault** (`test_reasoning_neural.py`, strict budget of `2,000` real `env.step` calls, CPU runtime ~2.6s):

| Stage | World Model Size | Agent | Solved | Real `env.step` Calls | Mental What-Ifs | Verified Plan Len |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| Stage 1: 5-Reg 2-Switch Sussman Trap (10 opaque actions) | — | Brute-Force BFS | Y | 358 | 0 | 7 |
| Stage 1: 5-Reg 2-Switch Sussman Trap (10 opaque actions) | — | Single-Switch Core | N | 29 | 0 | — |
| Stage 1: 5-Reg 2-Switch Sussman Trap (10 opaque actions) | **5,574 params** | **Tiny Neural Core** | **Y** | **47** | **27** | **7** |
| Stage 2: 10-Reg Compound Vault (20 opaque actions) | — | Brute-Force BFS | N | 2000 | 0 | — |
| Stage 2: 10-Reg Compound Vault (20 opaque actions) | — | Single-Switch Core | N | 59 | 0 | — |
| Stage 2: 10-Reg Compound Vault (20 opaque actions) | **6,859 params** | **Tiny Neural Core** | **Y** | **168** | **77** | **14** |

- **Brute-Force BFS** solves the 5-register vault in 358 steps but exhausts the 2,000-step budget on the 10-register vault.
- **Single-Switch Core** fails on both stages because its hand-written rule template cannot represent 2-switch `AND` locks.
- **Tiny Neural Core** solves both stages with optimal verified plans (`7` and `14` moves) in `47` and `168` real steps by discovering the compound locks mentally inside its ~6k-parameter MLP.

## Quickstart

Scripts 1–3 require **Python 3.10+** only (zero external dependencies). Script 4 requires PyTorch (`pip install -r requirements.txt`, CPU build is sufficient).

```bash
# Stage 1: Blocks World v1 (pure Python)
python3 test_reasoning_blocks.py

# Stage 2: Strict Black-Box Blocks World, no god-mode editing (pure Python)
python3 test_reasoning_blocks_v2.py

# Stage 3: Opaque Actions & Hidden Preconditions Vault (pure Python)
python3 test_reasoning_opaque.py

# Stage 4: Tiny PyTorch World Model + Mental "What-If" Simulation
pip install -r requirements.txt
python3 test_reasoning_neural.py
```

## Open Next Steps

- **Learned Neural Planner:** Replace the remaining Python LIFO goal-stack and topological clobber-reordering loop with a learned neural planner operating directly over the world model's latent space.
- **General Mental "What-If" Search:** Generalize mental counterfactual search beyond 1-bit and 2-bit flips to arbitrary `k`-switch conjunctions, disjunctions, and continuous or non-binary state spaces (e.g., gradient-based mental optimization over continuous state relaxations).
- **Partial Observability & Stochastic Dynamics:** Test online contradiction learning when transitions are noisy or observations are incomplete.

## License

[MIT](LICENSE)
