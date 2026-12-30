# Everbloom Roadmap

**Focus:** Machine learning foundations, frontier LLMs, agents,
reasoning, and embodied AI.

**Goal:** Turn completed coursework and upcoming courses into tested
implementations, reproducible experiments, practical projects, and
interactive Quarto articles.

## Progress at a glance

| Phase | Focus | Status |
|---|---|---|
| 1 | Core ML and frontier foundations | Completed coursework |
| 2 | Deep RL and ML systems | Next |
| 3A | LLMs, agents, and reasoning | Planned |
| 3C | 3D vision and robotics | Planned |
| 4 | Unified capstones | Planned |

Course completion and repository implementation are tracked separately.

## Phase 1 — Core and frontier foundations

### CS229 — Machine Learning
- [ ] Complete coursework.
- [ ] Implement linear and logistic regression.
- [ ] Implement decision trees, random forests, and SVMs.
- [ ] Implement K-means, PCA, and Gaussian mixtures.
- [ ] Publish a supervised learning comparison project.

### CS230 — Deep Learning
- [ ] Complete coursework.
- [ ] Implement a multilayer neural network in NumPy.
- [ ] Derive backpropagation and check gradients numerically.
- [ ] Rebuild the network in Keras and PyTorch.
- [ ] Compare initialization, regularization, and optimization methods.
- [ ] Publish a Quarto walkthrough with interactive learning curves.

### CS231N — Deep Learning for Computer Vision
- [ ] Complete coursework.
- [ ] Implement an MLP and backpropagation.
- [ ] Implement convolution, pooling, and a CNN.
- [ ] Implement residual blocks and vision attention.
- [ ] Compare models on a public image dataset.

### CS224N — Natural Language Processing
- [] Complete coursework.
- [ ] Implement word embeddings and negative sampling.
- [ ] Implement RNN, LSTM, and GRU models.
- [ ] Implement attention and a text classifier.
- [ ] Publish a sentiment analysis project.

### CME295 — Transformers and Large Language Models
- [] Complete coursework.
- [ ] Implement scaled dot-product and multi-head attention.
- [ ] Implement a decoder-only transformer.
- [ ] Build a small fine-tuning and RAG project.

### CS236 — Deep Generative Models
- [] Complete coursework.
- [ ] Implement an autoencoder and VAE.
- [ ] Implement a small autoregressive model.
- [ ] Implement a GAN and a diffusion baseline.
- [ ] Compare generated samples and evaluation methods.

### CS336 — Language Modeling from Scratch
- [] Complete coursework.
- [ ] Implement a tokenizer and small language model.
- [ ] Build a training loop with checkpointing and evaluation.
- [ ] Run a small scaling experiment within available compute.
- [ ] Publish a language model training report.

### CS234 — Reinforcement Learning
- [] Complete coursework.
- [ ] Implement value and policy iteration.
- [ ] Implement REINFORCE and actor-critic.
- [ ] Implement DQN and PPO.
- [ ] Compare learning curves across multiple seeds.

## Phase 2 — The bridge

### CS224R — Deep Reinforcement Learning
**Priority: 1**

- [ ] Study deep RL and imitation learning.
- [ ] Implement behavior cloning in a simulated environment.
- [ ] Implement and evaluate PPO.
- [ ] Study preference optimization and verifiable rewards.
- [ ] Build a small reasoning or control experiment.
- [ ] Publish a Quarto article comparing learning curves.

### CS229S — Systems for Machine Learning
**Priority: 2**

- [ ] Profile training and inference workloads.
- [ ] Study batching, memory use, and distributed training.
- [ ] Experiment with quantization and distillation.
- [ ] Benchmark KV caching and inference latency.
- [ ] Publish a throughput, latency, and memory comparison.

## Phase 3A — Frontier LLMs, agents, and reasoning

### CS324 — Advances in Foundation Models
- [ ] Study scaling, data, evaluation, and multimodality.
- [ ] Build a reproducible model evaluation harness.
- [ ] Compare quality, latency, and resource use.

### CS224V — Conversational Virtual Assistants
- [ ] Build a grounded retrieval-augmented assistant.
- [ ] Add tool use, state, and structured outputs.
- [ ] Evaluate task success and factual grounding.

### CS329X — Self-Improving AI Agents
- [ ] Build an agent with a measurable task environment.
- [ ] Implement feedback and iterative refinement.
- [ ] Compare against a non-adaptive baseline.
- [ ] Evaluate failures on held-out tasks.

## Phase 3C — Embodied AI, robotics, and 3D vision

### CS231A — Computer Vision: From 3D Reconstruction to Recognition
- [ ] Implement camera projection and calibration exercises.
- [ ] Study epipolar geometry and triangulation.
- [ ] Build a small 3D reconstruction pipeline.
- [ ] Explore NeRF or 3D Gaussian Splatting.
- [ ] Add language-based object grounding.

### CS237A — Principles of Robot Autonomy I
- [ ] Implement basic kinematics and state estimation.
- [ ] Implement motion planning and control baselines.
- [ ] Build a simulated navigation task.
- [ ] Compare planned and learned control.

## Phase 4 — Unified capstones

### 1. Verifiable reasoning post-training
**Courses:** CS336, CS234, CS224R, CS324

- [ ] Select a small open-weights model and verifiable task.
- [ ] Establish a base-model evaluation.
- [ ] Run supervised fine-tuning.
- [ ] Experiment with RL with verifiable rewards (e.g., GRPO).
- [ ] Compare accuracy, compute cost, and failure modes.
- [ ] Publish code, results, and a Quarto report.

### 2. 3D spatial grounding
**Courses:** CS231N, CS231A, CS224N

- [ ] Select a public RGB-D or point-cloud dataset.
- [ ] Build a 3D representation of a scene.
- [ ] Ground language queries to objects or regions.
- [ ] Evaluate localization and retrieval.
- [ ] Publish an interactive scene walkthrough.

### 3. Embodied vision-language-action agent
**Courses:** CS224V, CS224R, CS237A, CS229S

- [ ] Choose a simulated multi-step task.
- [ ] Build a perception and language-planning baseline.
- [ ] Connect planning to a controller or learned policy.
- [ ] Evaluate task success, latency, and robustness.
- [ ] Compare against a simpler non-language baseline.
- [ ] Publish a demo and reproducible experiment report.

## Definition of done — Each algorithm

- [ ] Explain intuition and derive the key equations.
- [ ] Implement the core algorithm in NumPy where applicable.
- [ ] Add unit tests for shapes, gradients, and edge cases.
- [ ] Reimplement in Keras where applicable.
- [ ] Reimplement in PyTorch where applicable.
- [ ] Compare outputs or gradients with matched parameters.
- [ ] Run at least one practical project.
- [ ] Use the original paper's dataset when feasible.
- [ ] Record dataset source, license, seed, metrics, and compute.
- [ ] Create an interactive Quarto walkthrough.
- [ ] Publish a shareable article with results and limitations.

## Paper reproduction levels

- [ ] **Level 1 — Architecture:** Implement and test the model.
- [ ] **Level 2 — Experiment:** Use the original data and settings
      where available and practical.
- [ ] **Level 3 — Results:** Compare with the paper under
      sufficiently similar conditions.

Document deviations rather than claiming an exact reproduction.
Use small datasets and models when hardware limits require it.

## Repository destinations

| Deliverable | Location |
|---|---|
| Model code | `src/everbloom/<category>/<algorithm>/` |
| Framework versions | `numpy/`, `keras/`, `pytorch/` within each algorithm |
| Tests | `tests/unit/`, `tests/parity/`, `tests/integration/` |
| Walkthroughs | `notebooks/<category>/<algorithm>/` |
| Training runs | `experiments/<category>/<algorithm>/` |
| Applications | `projects/<project_name>/` |
| Paper notes | `papers/<topic>/` |
| Blog posts | `articles/<category>/` |
| Dataset provenance | `data/README.md` |

## Immediate next milestone

- [ ] Set up the repository, tests, and Quarto website.
- [ ] Complete linear regression in NumPy.
- [ ] Add Keras and PyTorch versions and parity tests.
- [ ] Run a house-price prediction experiment.
- [ ] Publish the first interactive walkthrough and article.
- [ ] Begin CS224R alongside the next implementation.


## Project Structure

```text
your-repo/
├── pyproject.toml              # uv / pip editable install config
├── Taskfile.yml                # automate test, lint, quarto render
├── src/
│   └── everbloom/                 # <--- SINGLE SOURCE OF TRUTH (Pure NumPy)
│       ├── __init__.py
│       ├── core/               # Base interfaces (Module, Parameter, Tensor)
│       │   ├── module.py
│       │   └── initializers.py
│       ├── layers/             # Reusable layers (linear, dense, conv, rnn)
│       ├── activations/        # relu, sigmoid, tanh, softmax
│       ├── losses/             # mse, bce, cross_entropy
│       ├── optimizers/         # sgd, adam, rmsprop
│       ├── metrics/            # accuracy, r2, rmse
│       ├── models/             # Composed architectures (Sequential, LinearReg, MLP)
│       └── engine/             # Training loop (Trainer, DataLoader/Batcher)
│
├── tests/                      # pytest: Numerical gradient checks & PyTorch parity
│   ├── test_layers.py          # Compare ml_lib.layers.Linear vs torch.nn.Linear
│   ├── test_losses.py
│   └── test_models.py
│
├── adapters/                   # <--- FRAMEWORK PRACTICE (PyTorch & Keras)
│   ├── pytorch/                # Mirrors src/ml_lib/models/ using torch.nn
│   │   ├── linear_regression.py
│   │   └── mlp.py
│   └── keras/                  # Mirrors src/ml_lib/models/ using keras
│       ├── linear_regression.py
│       └── mlp.py
│
├── articles/                   # Quarto narrative & math explanations
│   ├── supervised/
│   │   ├── linear-regression.qmd   # Imports from ml_lib + adapters/
│   │   └── logistic-regression.qmd
│   └── _quarto.yml
│
├── experiments/                # Runnable scripts with configs (like your SeoulBikeData)
│   └── bike_demand/
│       ├── config.yaml
│       └── run.py              # CLI flag: --backend numpy|pytorch|keras
│
├── data/                       # raw/ and processed/ (gitignored large files)
└── assets/                     # Images/diagrams used across articles
```