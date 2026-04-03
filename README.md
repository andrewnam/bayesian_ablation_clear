# Understanding Task Representations in Neural Networks via Bayesian Ablation

Code for the paper:

> Andrew J. Nam, Declan Campbell, Thomas L. Griffiths, Jonathan D. Cohen, and Sarah-Jane Leslie. "Understanding Task Representations in Neural Networks via Bayesian Ablation." In *Proceedings of the 5th Conference on Causal Learning and Reasoning (CLeaR)*, 2026.

## Overview

This repository implements **ablation mask distributions (AMDs)**, a Bayesian framework for interpreting task representations in neural networks. Given a trained multitask network, the AMD characterizes which representation dimensions are important for each task by computing a posterior distribution over binary ablation masks.

We also provide a **GFlowNet** approximation that scales AMD inference to high-dimensional representations at roughly 1% of the compute cost of exhaustive enumeration.

The framework is demonstrated on the **Integrated Similarity and Categorization (ISC) model** (Giallanza et al., 2024), a multitask network trained on animal feature judgments from the Leuven Concepts Database.

## Installation

```bash
pip install -r requirements.txt
```

## Repository Structure

```
src/isc_ablation/
    isc_model.py       # ISC model (feed-forward multitask network)
    isc_dataset.py     # Dataset class for Leuven Concepts Database
    gflownet.py        # GFlowNet for approximating AMDs
    metrics.py         # Binary classification metrics
    utils.py           # Utilities (seeding, dataframe conversion)

scripts/
    evaluate_isc_masks.py   # Exhaustive mask evaluation (supports chunked parallelism)
    smoke_test_gfn.py       # GFlowNet smoke test

notebooks/
    train_isc_model.ipynb   # Train the ISC model
    analyses.ipynb          # AMD analyses (entropy, similarity, mutual information)
```

## Usage

### Training the ISC Model

See `notebooks/train_isc_model.ipynb`. The model takes context features of shape `(num_tasks, num_objects, num_features)` and learns task-specific and object-specific representations.

```python
from isc_ablation.isc_model import ISCModel

model = ISCModel(
    num_objects=350, num_tasks=36, num_outputs=2896,
    dim_object_embedding=64, dim_task_embedding=24,
    dim_context_dependent=64
)
model.train(context_features, num_epochs=30, null_task=True)
```

### Exhaustive Mask Evaluation

For small representation dimensions (e.g., d=24), all 2^d masks can be evaluated exhaustively:

```bash
python scripts/evaluate_isc_masks.py \
    --model_path model.pt \
    --features_path context_features.pt \
    --output_dir results/ \
    --chunk_idx 0 --num_chunks 16
```

### GFlowNet Approximation

For higher dimensions, use the GFlowNet to approximate the AMD:

```python
from isc_ablation.gflownet import GFlowNet, train_gflownet

gfn = GFlowNet(d=24, hidden_dim=1024, n_hidden=3)
losses = train_gflownet(
    gfn, isc_model, context_features, task_idx=0,
    n_gradient_steps=10000, epsilon=0.05
)
```

## Data

The ISC model is trained on the **Leuven Concepts Database**, which contains feature judgments for 350 animals across 2896 features organized into 36 feature classes (e.g., "has wings", "is domesticated").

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
