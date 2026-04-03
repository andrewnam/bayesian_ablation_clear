import random
from pathlib import Path

import numpy as np
import torch
import pandas as pd
import yaml


def load_config(config_path=None):
    """Load config.yaml and return a dict with resolved paths.

    Searches for config.yaml by walking up from this file's directory.
    All relative paths are resolved relative to the config file's location.
    Returns dict with 'data_dir', 'results_dir' as Path objects and 'device' as str.
    """
    if config_path is None:
        # Walk up from this file to find config.yaml
        search = Path(__file__).resolve().parent
        while search != search.parent:
            candidate = search / 'config.yaml'
            if candidate.exists():
                config_path = candidate
                break
            search = search.parent
        if config_path is None:
            # Auto-create from example if available
            search = Path(__file__).resolve().parent
            while search != search.parent:
                example = search / 'config.yaml.example'
                if example.exists():
                    import shutil
                    config_path = search / 'config.yaml'
                    shutil.copy(example, config_path)
                    break
                search = search.parent
            if config_path is None:
                raise FileNotFoundError(
                    "config.yaml not found. Copy config.yaml.example to config.yaml and edit paths."
                )

    config_path = Path(config_path).resolve()
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    root = config_path.parent
    cfg['data_dir'] = (root / cfg['data_dir']).resolve()
    cfg['results_dir'] = (root / cfg['results_dir']).resolve()

    # Resolve device
    device = cfg.get('device', 'auto')
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    cfg['device'] = device

    return cfg


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def to_long_df(array, dim_names, value_name: str | list = 'value', **kwargs):
    """
    Converts a multi-dimensional array to a long-format pandas DataFrame with labeled dimensions.
    """
    if isinstance(array, torch.Tensor):
        array = array.detach().cpu().numpy()
    shape = array.shape
    if isinstance(value_name, str):
        array = array.flatten()
        index = pd.MultiIndex.from_product([range(i) for i in shape], names=dim_names)
        df = pd.DataFrame(array, columns=[value_name], index=index).reset_index()
    else:
        array = array.reshape(-1, len(value_name))
        index = pd.MultiIndex.from_product([range(i) for i in shape[:-1]], names=dim_names)
        df = pd.DataFrame(array, columns=value_name, index=index).reset_index()
    for k, v in kwargs.items():
        i = len(v.shape)
        v = v.flatten()
        if isinstance(v, torch.Tensor):
            v = v.detach().cpu().numpy()
        while len(v) < len(df):
            v = np.repeat(v, shape[i])
            i += 1
        df[k] = v
    return df
