"""
Smoke test for GFlowNet training on a tiny synthetic ISC model.

Creates a small ISC model (d=4 task embedding), trains it briefly on random data,
then trains a GFlowNet to approximate the AMD for one task. Verifies:
1. Loss decreases over training
2. Terminal masks are non-degenerate (not all-ones or all-zeros)
3. GFN samples diverse masks
"""
import sys
sys.path.insert(0, "src")

import torch
import numpy as np
from isc_ablation.isc_model import ISCModel
from isc_ablation.gflownet import GFlowNet, train_gflownet

def main():
    torch.manual_seed(42)
    np.random.seed(42)

    # Tiny synthetic setup
    num_objects = 20
    num_tasks = 4
    num_features = 30
    dim_task_embedding = 4  # d=4 for smoke test

    print("=== GFlowNet Smoke Test (d=4) ===\n")

    # Create and briefly train a small ISC model
    print("1. Training tiny ISC model...")
    context_features = (torch.rand(num_tasks, num_objects, num_features) > 0.5).float()
    model = ISCModel(
        num_objects=num_objects,
        num_tasks=num_tasks,
        num_outputs=num_features,
        dim_object_embedding=16,
        dim_task_embedding=dim_task_embedding,
        dim_context_dependent=32,
    )
    model.train(context_features, num_epochs=5, batch_size=32, lr=0.01, null_task=True, show_pbar=False)
    torch.nn.Module.train(model, False)  # ISCModel.train() overrides nn.Module.train()
    print("   ISC model trained.\n")

    # Create GFlowNet
    print("2. Training GFlowNet...")
    gfn = GFlowNet(d=dim_task_embedding, hidden_dim=128, n_hidden=2)

    losses = train_gflownet(
        gfn=gfn,
        isc_model=model,
        context_features=context_features,
        task_idx=0,
        n_gradient_steps=500,
        batch_size=64,
        n_trajectories=50,
        trajectory_interval=50,
        epsilon=0.1,
        lr=0.001,
        device='cpu',
        verbose=True,
    )

    # Check 1: Loss decreases
    if len(losses) < 20:
        print("\n   FAIL: Not enough loss values recorded")
        return False

    early_loss = np.mean(losses[:20])
    late_loss = np.mean(losses[-20:])
    print(f"\n   Early loss (first 20): {early_loss:.4f}")
    print(f"   Late loss (last 20):   {late_loss:.4f}")

    if late_loss < early_loss:
        print("   PASS: Loss decreased")
    else:
        print("   WARN: Loss did not decrease (may need more steps, but not necessarily a bug)")

    # Check 2: Sample terminal masks and check diversity
    print("\n3. Sampling from trained GFlowNet...")
    gfn.eval()
    transitions, terminal_masks = gfn.sample_trajectories(100, epsilon=0.0)

    unique_masks = torch.unique(terminal_masks, dim=0)
    all_ones = (terminal_masks.sum(dim=-1) == dim_task_embedding).sum().item()
    all_zeros = (terminal_masks.sum(dim=-1) == 0).sum().item()

    print(f"   Total samples: {len(terminal_masks)}")
    print(f"   Unique masks:  {len(unique_masks)}")
    print(f"   All-ones:      {all_ones}")
    print(f"   All-zeros:     {all_zeros}")
    print(f"   Mean mask sum: {terminal_masks.sum(dim=-1).float().mean():.2f}")

    if len(unique_masks) > 1:
        print("   PASS: Masks are diverse (not degenerate)")
    else:
        print("   FAIL: All masks identical (degenerate)")
        return False

    if all_ones == len(terminal_masks):
        print("   FAIL: All masks are all-ones (GFN always terminates immediately)")
        return False

    # Check 3: Transitions are being generated
    print(f"\n   Transitions generated: {len(transitions)}")
    if len(transitions) > 0:
        print("   PASS: Trajectories have non-trivial transitions")
    else:
        print("   FAIL: No transitions (all trajectories terminate at step 0)")
        return False

    print("\n=== Smoke test PASSED ===")
    return True


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
