from dataclasses import dataclass
import torch
from torch.utils.data import Dataset
import einops


@dataclass
class ISCDatasetBatch:
    objects: torch.Tensor
    tasks: torch.Tensor
    features: torch.Tensor
    ctx_features: torch.Tensor
    
    def to(self, device):
        return ISCDatasetBatch(
            objects=self.objects.to(device),
            tasks=self.tasks.to(device),
            features=self.features.to(device),
            ctx_features=self.ctx_features.to(device)
        )
        
    def __len__(self):
        return self.objects.shape[0]


class ISCDataset(Dataset):
    def __init__(self, context_features):
        """
        context_features: torch.Tensor of shape (num_tasks, num_objects, num_features)
        """
        self.context_features = context_features
        self.objects = einops.repeat(
            torch.arange(context_features.shape[1], device=context_features.device),
            'i -> (n i)', 
            n=context_features.shape[0]
        )
        self.tasks = einops.repeat(
            torch.arange(context_features.shape[0], device=context_features.device),
            'i -> (i n)', 
            n=context_features.shape[1]
        )
        self.features = einops.repeat(context_features.any(0).float(), 'o f -> (n o) f', n=context_features.shape[0])
        self.ctx_features = context_features.flatten(0, 1)
    
    @staticmethod
    def collate(batch):
        # Extract and stack each component of the batch
        objects = torch.stack([item['object'] for item in batch])
        tasks = torch.stack([item['task'] for item in batch])
        features = torch.stack([item['features'] for item in batch])
        ctx_features = torch.stack([item['ctx_features'] for item in batch])
        return ISCDatasetBatch(objects=objects, tasks=tasks, features=features, ctx_features=ctx_features)

        
    @property
    def num_tasks(self):
        return self.context_features.shape[0]
        
    @property
    def num_objects(self):
        return self.context_features.shape[1]
    
    @property
    def num_features(self):
        return self.context_features.shape[2]
        
    def __len__(self):
        return self.ctx_features.shape[0]
    
    def __getitem__(self, idx):
        return {
            'object': self.objects[idx],
            'task': self.tasks[idx],
            'features': self.features[idx],
            'ctx_features': self.ctx_features[idx]
        }
