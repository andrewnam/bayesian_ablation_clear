import itertools
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm.auto import trange, tqdm
import pandas as pd
import numpy as np

from .isc_dataset import ISCDataset
from .metrics import get_binary_classification_metrics


class ISCModel(nn.Module):
    def __init__(self, num_objects, num_tasks, num_outputs, 
                 dim_object_embedding=64, 
                 dim_task_embedding=16,
                 dim_context_dependent=128,
                 unif_init=None, # In ISC paper, this was 0.01
                 nonlinearity=nn.Sigmoid()):
        super().__init__()
        self.num_objects = num_objects
        self.num_tasks = num_tasks
        self.num_outputs = num_outputs
        self.dim_object_embedding = dim_object_embedding
        self.dim_task_embedding = dim_task_embedding
        self.dim_context_dependent = dim_context_dependent
        self.nonlinearity = nonlinearity
        self.object_embedding = nn.Embedding(num_objects, dim_object_embedding)
        self.task_embedding = nn.Embedding(num_tasks, dim_task_embedding)
        self.linear_ctx = nn.Linear(dim_object_embedding + dim_task_embedding, dim_context_dependent)
        self.linear_object_out = nn.Linear(dim_object_embedding, num_outputs)
        self.linear_ctx_out = nn.Linear(dim_context_dependent, num_outputs)
        
        if unif_init is not None:
            for param in self.parameters():
                nn.init.uniform_(param.data, a=-unif_init, b=unif_init)
        self._properties = {}
        
    @property
    def device(self):
        return next(self.parameters()).device
    
    
    @property
    def object_masks(self):
        if 'object_masks' not in self._properties:
            masks = list(itertools.product([0, 1], repeat=self.dim_object_embedding))
            masks = torch.tensor(masks, device=self.device)
            self._properties['object_masks'] = masks
        return self._properties['object_masks']
    
    @property
    def task_masks(self):
        if 'task_masks' not in self._properties:
            masks = list(itertools.product([0, 1], repeat=self.dim_task_embedding))
            masks = torch.tensor(masks, device=self.device)
            self._properties['task_masks'] = masks
        return self._properties['task_masks']
        
    def forward(self, objects, tasks, object_mask=None, task_mask=None):
        h_obj = self.nonlinearity(self.object_embedding(objects))
        h_task = self.nonlinearity(self.task_embedding(tasks))
        
        if object_mask is not None:
            h_obj = object_mask * h_obj
        if task_mask is not None:
            h_task = task_mask * h_task
            
        h = torch.cat([h_obj, h_task], dim=-1)
        h = self.nonlinearity(self.linear_ctx(h))
        return self.linear_object_out(h_obj), self.linear_ctx_out(h)
    
    def fit(self, context_features, num_epochs=30, batch_size=64, lr=.05, null_task=False, eval_frequency=0, show_pbar=True):
        """Train the ISC model.

        Args:
            null_task: If True, add a null task to the training data.
                The null task representation is all zeros and trained to predict all zeros.
        """
        nn.Module.train(self, True)
        optimizer = optim.Adam(self.parameters(), lr=lr)
        criterion = nn.BCEWithLogitsLoss()
        dataset = ISCDataset(context_features.to(self.device))
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, collate_fn=ISCDataset.collate)

        df_evals = []
        num_updates = 0

        # Wrapping the outer loop in tqdm
        if show_pbar:
            iterator = trange(num_epochs, leave=False, disable=not show_pbar, desc="Epochs")
        else:
            iterator = range(num_epochs)
        for epoch in iterator:
            for batch in dataloader:
                if null_task:
                    objects = torch.cat([batch.objects, batch.objects], dim=0)
                    tasks = torch.cat([batch.tasks, batch.tasks], dim=0)
                    mask0 = torch.zeros(len(batch.tasks), self.dim_task_embedding, device=self.device)
                    mask1 = torch.ones(len(batch.tasks), self.dim_task_embedding, device=self.device)
                    mask = torch.cat([mask0, mask1], dim=0)
                    obj_logits, ctx_logits = self(objects, tasks, task_mask=mask)
                    obj_logits = obj_logits[:len(batch.objects)]
                    null_logits = ctx_logits[:len(batch.objects)]
                    ctx_logits = ctx_logits[len(batch.objects):]
                    logits = torch.cat([obj_logits, null_logits, ctx_logits], dim=0)
                    targets = torch.cat([batch.features, 
                                        torch.zeros_like(batch.features),
                                        batch.ctx_features], dim=0)
                    loss = criterion(logits, targets)
                else:
                    obj_logits, ctx_logits = self(batch.objects, batch.tasks)
                    logits = torch.cat([obj_logits, ctx_logits], dim=0)
                    targets = torch.cat([batch.features, batch.ctx_features], dim=0)
                    loss = criterion(logits, targets)

                loss.backward()
                optimizer.step()
                optimizer.zero_grad()

                num_updates += 1
                if eval_frequency > 0 and num_updates % eval_frequency == 0:
                    df = self.evaluate(context_features, show_pbar=False)
                    df['update'] = num_updates
                    df_evals.append(df)

        if len(df_evals) == 0 or num_updates % eval_frequency != 0:
            df = self.evaluate(context_features, show_pbar=False)
            df['update'] = num_updates
            df_evals.append(df)
        df_evals = pd.concat(df_evals)
        return df_evals
                
    def evaluate(self, context_features, show_pbar=True):
        task_mask = torch.ones(1, self.dim_task_embedding, device=context_features.device)
        return self.evaluate_all_masks(context_features, mask_type='task', output_type='task', masks=task_mask, show_pbar=show_pbar)

    @torch.inference_mode()
    def evaluate_all_masks(self, context_features, mask_type: str, output_type: str, masks=None, n=None, show_pbar=True):
        """
        Returns a dataframe with task-level metrics for each mask
        """
        assert output_type in ['object', 'task']
        if mask_type == 'object':
            if masks is None:
                masks = self.object_masks
        elif mask_type == 'task':
            if masks is None:
                masks = self.task_masks
        else:
            raise ValueError(f"Invalid mask_type: {mask_type}")
        if n is not None:
            masks = masks[np.random.choice(len(masks), n, replace=False)]
            
        features = context_features.bool().flatten(0, 1)
        dataset = ISCDataset(context_features.to(self.device))
        task_idx_masks = [(dataset.tasks == task_idx) for task_idx in range(context_features.shape[0])]
        task_idx_masks = [torch.where(task_idx_masks[i])[0] for i in range(len(task_idx_masks))]
        
        rows = []
        if show_pbar:
            masks = tqdm(masks, leave=False)
        for mask_idx, mask in enumerate(masks):
            if mask_type == 'object':
                obj_logits, ctx_logits = self(dataset.objects, dataset.tasks, object_mask=mask)
            else:
                obj_logits, ctx_logits = self(dataset.objects, dataset.tasks, task_mask=mask)
            
            if output_type == 'object':
                y_pred = (obj_logits > 0)
            else:
                y_pred = (ctx_logits > 0)
            
            for task_idx in range(context_features.shape[0]):
                task_idx_mask = task_idx_masks[task_idx]
                row = {'mask_idx': mask_idx, 'task': task_idx}
                metrics = get_binary_classification_metrics(y_pred[task_idx_mask], features[task_idx_mask])
                row.update({k: v for k, v in metrics.items()})
                rows.append(row)
        df_masked = pd.DataFrame(rows)
        return df_masked
