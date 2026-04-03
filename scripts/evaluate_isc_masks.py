import numpy as np
import torch
import pandas as pd
import argparse
import itertools
from pathlib import Path
from tqdm import tqdm
import torch.nn as nn
import einops
from isc_ablation.isc_model import ISCModel


def load_model(model_path, context_features, device):
    """
    Load the ISC model and its parameters from the given model path.

    Args:
        model_path (str): Path to the model file ('model.pt').
        context_features (torch.Tensor): Context features for determining model parameters.
        device (str): Device to load the model onto ('cuda' or 'cpu').

    Returns:
        ISCModel: The loaded ISC model.
    """
    isc_model_params = {
        'num_objects': context_features.shape[1],
        'num_tasks': context_features.shape[0],
        'num_outputs': context_features.shape[2],
        'dim_object_embedding': 64,
        'dim_task_embedding': 24,
        'nonlinearity': nn.Sigmoid(),
    }
    isc_model = ISCModel(**isc_model_params).to(device)
    isc_model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True), strict=False)
    return isc_model


def generate_masks_for_chunk(num_bits, num_chunk_bits, chunk_idx, lazy_load=True, dtype=torch.float, device='cpu'):
    """
    Lazily generates all masks for a specific chunk based on the first k bits,
    using itertools for efficient iteration.

    Args:
        chunk_idx (int): Index of the chunk (determined by the first k bits).
        d (int): Total length of each mask (default: 24).
        k (int): Number of bits used to split into chunks (default: 4).
            This means that there are 2**k chunks in total.

    Yields:
        torch.Tensor: A mask tensor of shape (d,).
    """
    prefix = tuple(int(bit) for bit in f"{chunk_idx:0{num_chunk_bits}b}")
    
    suffix_length = num_bits - num_chunk_bits
    if lazy_load:
        return (torch.tensor(prefix + mask, dtype=dtype, device=device) for mask in itertools.product([0, 1], repeat=suffix_length))
    else:
        suffixes = list(itertools.product([0, 1], repeat=suffix_length))
        suffixes = torch.tensor(suffixes, dtype=dtype, device=device)
        prefixes = einops.repeat(torch.tensor(prefix, dtype=dtype, device=device), 'd -> n d', n=len(suffixes))
        masks = torch.cat([prefixes, suffixes], dim=1)
        return masks


def process_chunk(datasets_dir, model_path, chunk_idx, num_chunk_bits, device):
    """
    Processes a chunk of masks, evaluates them, and saves results to a Parquet file.

    Args:
        datasets_dir (str): Path to the dataset directory containing 'isc_raw_feature_values.npy'.
        model_path (str): Path to the model file ('model.pt').
        chunk_idx (int): Index of the chunk to process.
        num_chunk_bits (int): Number of bits to divide the mask space into chunks.
        device (str): Device to run computations ('cuda' or 'cpu').
    """
    # Load context features
    context_features = torch.load(f"{datasets_dir}/context_features.pt", weights_only=True, map_location=device)

    # Load model
    isc_model = load_model(model_path, context_features, device)

    # Generate masks for the chunk
    masks = generate_masks_for_chunk(
        isc_model.dim_task_embedding,
        num_chunk_bits,
        chunk_idx,
        lazy_load=False,
        device=device
    )

    # Evaluate masks
    print(f"Evaluating masks of size {isc_model.dim_task_embedding} in {2**num_chunk_bits} chunks for chunk {chunk_idx}...")
    df = isc_model.evaluate_all_masks(context_features, mask_type='task', output_type='task', masks=masks)
    print(f"Finished evaluating {len(df)} masks for chunk {chunk_idx}")

    # Prepare output path
    output_base_dir = Path(model_path).parent / "mask_evaluations"
    output_base_dir.mkdir(parents=True, exist_ok=True)
    df_path = output_base_dir / f"chunk_{chunk_idx}.parquet"

    # Save results
    df.to_parquet(df_path)
    print(f"Results saved to {df_path}")


def main():
    parser = argparse.ArgumentParser(description="Process a chunk of masks and evaluate ISC model.")
    parser.add_argument("--datasets_dir", type=str, required=True, help="Path to the dataset directory.")
    parser.add_argument("--model_path", type=str, required=True, help="Path to the model file.")
    parser.add_argument("--chunk_idx", type=int, required=True, help="Index of the chunk to process.")
    parser.add_argument("--num_chunk_bits", type=int, required=True, help="Number of bits used to split the mask space into chunks.")
    parser.add_argument("--device", type=str, default="cuda", help="Device for computations ('cuda' or 'cpu').")

    args = parser.parse_args()

    process_chunk(
        datasets_dir=args.datasets_dir,
        model_path=args.model_path,
        chunk_idx=args.chunk_idx,
        num_chunk_bits=args.num_chunk_bits,
        device=args.device,
    )


if __name__ == "__main__":
    main()
