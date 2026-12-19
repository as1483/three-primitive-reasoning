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
5. **`test_reasoning_neural_planner.py`** *(Stage 5 — Pure Neural World Model + Neural Planner, Python + PyTorch)*: **Removes all remaining hand-written planner crutches** (zero Python goal stack, zero clobber detector/topological sorter, zero 1-bit/2-bit switch enumerator, zero action-effect dictionary). Pairs `TinyWorldModel` with a hindsight self-trained `TinyNeuralPlanner` (**11,153 total params** on Stage 1; **13,728 total params** on Stage 2) and narrow neural-guided mental beam search.
6. **`test_reasoning_code_synth.py`** *(Stage 6 — Program Synthesis + Recursive Function Abstraction, Python + PyTorch, zero Transformers)*: **Adds compositional abstraction on an opaque 2-register integer machine.** Uses pre-allocated op slots (`MAX_OPS = 12`, **10,640 total params**: `TinyWorldModel = 5,315`, `TinyNeuralPlanner = 5,325`) to compress solved programs into reusable recursive functions (`FN_0`, `FN_1`, ...) and solve multi-test program synthesis tasks in imagination.

## Benchmark Results

### Compound 2-Switch Opaque Vault (`test_reasoning_neural.py` & `test_reasoning_neural_planner.py`)

Strict budget of `2,000` real `env.step` calls, CPU:

| Stage | Model Size | Agent | Solved | Real `env.step` Calls | Mental Compute | Verified Plan Len |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| Stage 1: 5-Reg 2-Switch Sussman Trap (10a) | — | Brute-Force BFS | Y | 358 | 0 | 7 |
| Stage 1: 5-Reg 2-Switch Sussman Trap (10a) | — | Single-Switch Core | N | 29 | 0 | — |
| Stage 1: 5-Reg 2-Switch Sussman Trap (10a) | 5,574 params | Tiny Neural Core (Stage 4) | **Y** | **47** | 27 what-ifs | **7** |
| Stage 1: 5-Reg 2-Switch Sussman Trap (10a) | 11,153 params | **Pure Neural Core (Stage 5)** | **Y** | **133** | 239 nodes | **7** |
| Stage 2: 10-Reg Compound Vault (20a) | — | Brute-Force BFS | N | 2000 | 0 | — |
| Stage 2: 10-Reg Compound Vault (20a) | — | Single-Switch Core | N | 59 | 0 | — |
| Stage 2: 10-Reg Compound Vault (20a) | 6,859 params | Tiny Neural Core (Stage 4) | **Y** | **168** | 77 what-ifs | **14** |
| Stage 2: 10-Reg Compound Vault (20a) | 13,728 params | **Pure Neural Core (Stage 5)** | **Y** | **1793** | 23,128 nodes | **20** |

### Progressive Program Synthesis (`test_reasoning_code_synth.py`)

Strict budget of `2,000` real interpreter calls/task, **10,640 total params** (`TinyWorldModel = 5,315`, `TinyNeuralPlanner = 5,325`), zero Transformers:

| Task | Agent | Solved | Held-Out | Real Calls | Mental Nodes | Program Len | Synthesized Program |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| Task 1: `double_plus_one` `(2x+1, y)` | Brute-Force BFS | Y | Y | 102 | 0 | 2 | `x = x * 2; x = x + 1` |
| Task 1: `double_plus_one` `(2x+1, y)` | Neural Core (Flat) | Y | Y | 60 | 420 | 2 | `x = x * 2; x = x + 1` |
| Task 1: `double_plus_one` `(2x+1, y)` | **Neural Core + Recursion** | **Y** | **Y** | **60** | **420** | **2** | `x = x * 2; x = x + 1` *(saved as `FN_0`)* |
| Task 2: `quad_plus_three` `(4x+3, y)` | Brute-Force BFS | N | N | 2000 | 0 | — | — |
| Task 2: `quad_plus_three` `(4x+3, y)` | Neural Core (Flat) | Y | Y | 96 | 2880 | 4 | `x = x * 2; x = x + 1; x = x * 2; x = x + 1` |
| Task 2: `quad_plus_three` `(4x+3, y)` | **Neural Core + Recursion** | **Y** | **Y** | **36** | **810** | **2** | `FN_0; FN_0` *(saved as `FN_1`)* |
| Task 3: `oct_plus_seven_and_save` `(8x+7, x)` | Brute-Force BFS | N | N | 2000 | 0 | — | — |
| Task 3: `oct_plus_seven_and_save` `(8x+7, x)` | Neural Core (Flat) | Y | Y | 48 | 1170 | 8 | `y = x; x = x + y; x = x + 1; x = x * 2; x = x * 2; x = x + 1; x = x + 1; x = x + 1` |
| Task 3: `oct_plus_seven_and_save` `(8x+7, x)` | **Neural Core + Recursion** | **Y** | **Y** | **15** | **90** | **3** | `y = x; FN_1; FN_0` |

## Quickstart

Scripts 1–3 require **Python 3.10+** only (zero external dependencies). Scripts 4–6 require PyTorch (`pip install -r requirements.txt`, CPU build is sufficient).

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

# Stage 5: Pure Neural World Model + Hindsight Neural Planner (zero hand-written planner rules)
python3 test_reasoning_neural_planner.py

# Stage 6: Pure Neural Program Synthesis + Recursive Function Abstraction (zero Transformers)
python3 test_reasoning_code_synth.py
```

## Open Next Steps

- **Sample-Efficient Curiosity for Deep Chains:** Tighten Stage 5's real-step efficiency on the 10-register vault via learned frontier-reaching policies and epistemic uncertainty.
- **Control Flow & Loops in Program Synthesis:** Extend Stage 6's recursive abstraction to conditional branches and bounded loops learned from input/output traces.
- **Partial Observability & Stochastic Dynamics:** Test online contradiction learning when transitions are noisy or observations are incomplete.

## License

[MIT](LICENSE)
