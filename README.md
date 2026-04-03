# Understanding Task Representations in Neural Networks via Bayesian Ablation

Code for the paper:

> Andrew J. Nam, Declan Campbell, Thomas L. Griffiths, Jonathan D. Cohen, and Sarah-Jane Leslie. "Understanding Task Representations in Neural Networks via Bayesian Ablation." In *Proceedings of the 5th Conference on Causal Learning and Reasoning (CLeaR)*, 2026.

## Overview

This repository implements **ablation mask distributions (AMDs)**, a Bayesian framework for interpreting task representations in neural networks. Given a trained multitask network, the AMD characterizes which representation dimensions are important for each task by computing a posterior distribution over binary ablation masks.

We also provide a **GFlowNet** approximation that scales AMD inference to high-dimensional representations at roughly 1% of the compute cost of exhaustive enumeration.

The framework is demonstrated on the **Integrated Similarity and Categorization (ISC) model** (Giallanza et al., 2024), a multitask network trained on animal feature judgments from the Leuven Concepts Database.

## Setup

```bash
# Clone and install
git clone https://github.com/andrewnam/bayesian_ablation_clear.git
cd bayesian_ablation_clear
pip install -e .            # core dependencies
pip install -e ".[notebooks]"  # include Jupyter (optional)

# Create your config (paths, device)
cp config.yaml.example config.yaml
# Edit config.yaml if you want to change data/results paths or device
```

The default `config.yaml` points to `data/` (included in the repo) and `results/` (created as needed).

## Reproducing the Paper

The full pipeline has three steps:

### Step 1: Train ISC models

See `notebooks/train_isc_model.ipynb`, or run in a script:

```python
import torch
from torch import nn
from isc_ablation.isc_model import ISCModel
from isc_ablation.utils import load_config, seed_all

cfg = load_config()
context_features = torch.load(cfg['data_dir'] / 'context_features.pt', weights_only=True)

for model_idx in range(10):
    seed_all(model_idx)
    model = ISCModel(
        num_objects=350, num_tasks=36, num_outputs=2896,
        dim_object_embedding=64, dim_task_embedding=24,
        nonlinearity=nn.Sigmoid()
    ).to(cfg['device'])
    model.fit(context_features, lr=0.01, num_epochs=150, null_task=True)

    model_dir = cfg['results_dir'] / f'h24/model_{model_idx}'
    model_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), model_dir / 'model.pt')
```

### Step 2: Evaluate all ablation masks

Exhaustive evaluation of all 2^24 masks, parallelized across chunks:

```bash
# Split into 256 chunks (2^8), run each on GPU
for i in $(seq 0 255); do
    python scripts/evaluate_isc_masks.py \
        --datasets_dir data/ \
        --model_path results/h24/model_0/model.pt \
        --chunk_idx $i \
        --num_chunk_bits 8 \
        --device cuda
done
```

Each chunk writes a parquet file to `results/h24/model_0/mask_evaluations/`. This step is compute-intensive (~100 GPU-hours total across 10 models and 36 tasks).

### Step 3: Run analyses

Open `notebooks/analyses.ipynb`. This computes AMD entropy, mutual information, task similarity (KL-divergence, Wasserstein distance), and generates all paper figures.

### Alternative: GFlowNet approximation

For larger models where exhaustive evaluation is infeasible, use the GFlowNet to approximate the AMD at ~1% compute cost:

```python
from isc_ablation.gflownet import GFlowNet, train_gflownet

gfn = GFlowNet(d=24, hidden_dim=1024, n_hidden=3)
losses = train_gflownet(
    gfn, isc_model, context_features, task_idx=0,
    n_gradient_steps=10000, epsilon=0.05
)
```

To verify the GFlowNet code works:
```bash
python scripts/smoke_test_gfn.py
```

## Repository Structure

```
config.yaml.example        # Template config (copy to config.yaml)
data/
    context_features.pt    # Leuven Concepts Database features (36 x 350 x 2896)
    tasks.tsv              # Task metadata (36 feature classes)
src/isc_ablation/
    isc_model.py           # ISC model (feed-forward multitask network)
    isc_dataset.py         # Dataset class for Leuven Concepts Database
    gflownet.py            # GFlowNet for approximating AMDs
    metrics.py             # Binary classification metrics
    utils.py               # Config loading, seeding, dataframe utilities
scripts/
    evaluate_isc_masks.py  # Exhaustive mask evaluation (chunked for parallelism)
    smoke_test_gfn.py      # GFlowNet smoke test
notebooks/
    train_isc_model.ipynb  # Train ISC models
    analyses.ipynb         # AMD analyses and paper figures
```

## Data

The ISC model is trained on the **Leuven Concepts Database** (De Deyne et al., 2008), which contains feature judgments for 350 animals across 2,896 features organized into 36 feature classes. The processed data (`context_features.pt`) is included in the repository.

## Citation

```bibtex
@inproceedings{nam2026bayesian,
    title={Understanding Task Representations in Neural Networks via Bayesian Ablation},
    author={Nam, Andrew J. and Campbell, Declan and Griffiths, Thomas L. and Cohen, Jonathan D. and Leslie, Sarah-Jane},
    booktitle={Proceedings of the 5th Conference on Causal Learning and Reasoning (CLeaR)},
    year={2026}
}
```

## License

See [LICENSE](LICENSE).
