import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from collections import deque


class GFlowNet(nn.Module):
    """
    GFlowNet for approximating the ablation mask distribution (AMD).

    The model learns to sample binary ablation masks proportional to a reward
    function derived from task performance. Each trajectory starts from a mask
    of all 1s and sequentially sets bits to 0 until termination.

    Architecture: MLP with 3 hidden layers (1024 units, ELU activation).
    Input: current mask state m^(j) of dimension d.
    Output: 2d+1 vector decoded into forward policy (d+1: d bits + termination)
            and backward policy (d bits).
    """

    def __init__(self, d, hidden_dim=1024, n_hidden=3):
        super().__init__()
        self.d = d

        layers = []
        in_dim = d
        for _ in range(n_hidden):
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(nn.ELU())
            in_dim = hidden_dim
        layers.append(nn.Linear(in_dim, 2 * d + 1))
        self.net = nn.Sequential(*layers)

    def forward(self, mask):
        """
        Args:
            mask: binary mask tensor of shape (..., d)
        Returns:
            forward_logits: shape (..., d+1) - logits for [set bit 0 to 0, ..., set bit d-1 to 0, terminate]
            backward_logits: shape (..., d) - logits for [restore bit 0, ..., restore bit d-1]
        """
        out = self.net(mask)
        forward_logits = out[..., :self.d + 1]
        backward_logits = out[..., self.d + 1:]
        return forward_logits, backward_logits

    def get_forward_policy(self, mask):
        """
        Get the forward policy distribution, masking out bits already set to 0.

        Args:
            mask: shape (..., d), current binary mask
        Returns:
            log_probs: shape (..., d+1), log probabilities over actions
                       [set bit_0 to 0, ..., set bit_{d-1} to 0, terminate]
        """
        forward_logits, _ = self.forward(mask)
        # Mask out actions for bits already set to 0 (can't ablate twice)
        action_mask = torch.cat([mask, torch.ones_like(mask[..., :1])], dim=-1)
        forward_logits = forward_logits.masked_fill(action_mask == 0, -1e9)
        return F.log_softmax(forward_logits, dim=-1)

    def get_backward_policy(self, mask):
        """
        Get the backward policy distribution, masking out bits already set to 1.

        Args:
            mask: shape (..., d), current binary mask
        Returns:
            log_probs: shape (..., d), log probabilities over actions
                       [restore bit_0, ..., restore bit_{d-1}]
        """
        _, backward_logits = self.forward(mask)
        # Mask out bits already set to 1 (can only restore ablated bits)
        action_mask = 1.0 - mask
        backward_logits = backward_logits.masked_fill(action_mask == 0, -1e9)
        return F.log_softmax(backward_logits, dim=-1)

    def get_termination_log_prob(self, mask):
        """
        Get log P(terminate | mask).
        """
        log_probs = self.get_forward_policy(mask)
        return log_probs[..., -1]

    @torch.no_grad()
    def sample_trajectories(self, n_trajectories, epsilon=0.0):
        """
        Sample trajectories starting from all-1s mask.

        Args:
            n_trajectories: number of trajectories to sample
            epsilon: probability of uniform random action (off-policy exploration)

        Returns:
            transitions: list of (mask, action, next_mask) tuples
            terminal_masks: tensor of shape (n_trajectories, d)
        """
        device = next(self.parameters()).device
        masks = torch.ones(n_trajectories, self.d, device=device)
        all_transitions = []
        active = torch.ones(n_trajectories, dtype=torch.bool, device=device)
        terminal_masks = torch.zeros(n_trajectories, self.d, device=device)

        for step in range(self.d):
            if not active.any():
                break

            current_masks = masks[active]
            log_probs = self.get_forward_policy(current_masks)

            # Epsilon-greedy exploration
            if epsilon > 0:
                explore = torch.rand(current_masks.shape[0], device=device) < epsilon
                if explore.any():
                    # Uniform over valid actions
                    valid_mask = torch.cat([current_masks, torch.ones_like(current_masks[:, :1])], dim=-1)
                    uniform_logits = torch.zeros_like(log_probs)
                    uniform_logits = uniform_logits.masked_fill(valid_mask == 0, -1e9)
                    uniform_log_probs = F.log_softmax(uniform_logits, dim=-1)
                    log_probs[explore] = uniform_log_probs[explore]

            actions = torch.distributions.Categorical(logits=log_probs).sample()

            # Separate terminate vs ablate
            terminate = actions == self.d
            ablate = ~terminate

            # Record transitions for non-terminating actions
            if ablate.any():
                ablate_indices = torch.where(active)[0][ablate]
                ablate_actions = actions[ablate]
                parent_masks = masks[ablate_indices].clone()
                next_masks = parent_masks.clone()
                next_masks[torch.arange(len(ablate_actions)), ablate_actions] = 0
                masks[ablate_indices] = next_masks

                for i in range(len(ablate_indices)):
                    all_transitions.append((
                        parent_masks[i],
                        ablate_actions[i].item(),
                        next_masks[i]
                    ))

            # Record terminal masks
            if terminate.any():
                term_indices = torch.where(active)[0][terminate]
                terminal_masks[term_indices] = masks[term_indices]
                active[term_indices] = False

        # Any still-active trajectories terminate at current state
        if active.any():
            terminal_masks[active] = masks[active]

        return all_transitions, terminal_masks


class ReplayBuffer:
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)

    def add(self, transitions):
        """Add a list of (parent_mask, action, child_mask) transitions."""
        self.buffer.extend(transitions)

    def sample(self, batch_size):
        """Sample a batch of transitions."""
        indices = np.random.choice(len(self.buffer), size=min(batch_size, len(self.buffer)), replace=False)
        batch = [self.buffer[i] for i in indices]
        parent_masks = torch.stack([t[0] for t in batch])
        actions = torch.tensor([t[1] for t in batch])
        child_masks = torch.stack([t[2] for t in batch])
        return parent_masks, actions, child_masks

    def __len__(self):
        return len(self.buffer)


def compute_reward(isc_model, context_features, mask, task_idx):
    """
    Compute the odds-ratio reward R(m, t) = P(c|t,m) / (1 - P(c|t,m)).

    P(c|t,m) is the geometric mean of sensitivity and specificity,
    smoothed using the expected value of a Beta distribution for numerical stability.
    """
    device = next(isc_model.parameters()).device
    mask = mask.to(device)
    context_features = context_features.to(device)

    features = context_features.bool()
    task_features = features[task_idx]  # (num_objects, num_features)

    objects = torch.arange(context_features.shape[1], device=device)
    tasks = torch.full_like(objects, task_idx)

    if mask.dim() == 1:
        mask = mask.unsqueeze(0)

    rewards = []
    for m in mask:
        task_mask = m.unsqueeze(0).expand(len(objects), -1)
        _, ctx_logits = isc_model(objects, tasks, task_mask=task_mask)
        predictions = ctx_logits > 0

        # Sensitivity: correct predictions on positive targets
        pos_mask = task_features
        neg_mask = ~task_features

        # Beta-smoothed counts for numerical stability
        a = (predictions & pos_mask).sum().float()  # true positives
        b = (~predictions & pos_mask).sum().float()  # false negatives
        c = (~predictions & neg_mask).sum().float()  # true negatives
        d_count = (predictions & neg_mask).sum().float()  # false positives

        sensitivity = (a + 1) / (a + b + 2)
        specificity = (c + 1) / (c + d_count + 2)

        accuracy = torch.sqrt(sensitivity * specificity)
        reward = accuracy / (1 - accuracy + 1e-10)
        rewards.append(reward)

    return torch.stack(rewards)


def compute_detailed_balance_loss(gfn, parent_masks, actions, child_masks,
                                  parent_rewards, child_rewards):
    """
    Compute the detailed balance loss for a batch of transitions.

    L = (log R(m_parent)/R(m_child)
         + log P(T|m_child)/P(T|m_parent)
         + log P_f(m_child|m_parent)/P_b(m_parent|m_child))^2
    """
    device = next(gfn.parameters()).device
    parent_masks = parent_masks.to(device)
    child_masks = child_masks.to(device)
    actions = actions.to(device)
    parent_rewards = parent_rewards.to(device)
    child_rewards = child_rewards.to(device)

    # Log reward ratio
    log_reward_ratio = torch.log(parent_rewards + 1e-10) - torch.log(child_rewards + 1e-10)

    # Log termination probability ratio
    log_term_child = gfn.get_termination_log_prob(child_masks)
    log_term_parent = gfn.get_termination_log_prob(parent_masks)
    log_term_ratio = log_term_child - log_term_parent

    # Log forward policy
    forward_log_probs = gfn.get_forward_policy(parent_masks)
    log_pf = forward_log_probs[torch.arange(len(actions)), actions]

    # Log backward policy: action is restoring the bit that was set to 0
    backward_log_probs = gfn.get_backward_policy(child_masks)
    log_pb = backward_log_probs[torch.arange(len(actions)), actions]

    # Detailed balance loss
    residual = log_reward_ratio + log_term_ratio + log_pf - log_pb
    loss = (residual ** 2).mean()
    return loss


def train_gflownet(gfn, isc_model, context_features, task_idx,
                    n_gradient_steps=10000,
                    replay_capacity=None,
                    batch_size=1000,
                    n_trajectories=250,
                    trajectory_interval=100,
                    epsilon=0.05,
                    lr=0.001,
                    device='cpu',
                    verbose=True):
    """
    Train a GFlowNet to approximate the AMD for a given task.

    Args:
        gfn: GFlowNet model
        isc_model: trained ISC model (frozen)
        context_features: tensor of shape (num_tasks, num_objects, num_features)
        task_idx: which task to train for
        n_gradient_steps: total number of gradient updates
        replay_capacity: max transitions in replay buffer (default: 0.01 * 2^d)
        batch_size: transitions per gradient update
        n_trajectories: trajectories to sample per exploration round
        trajectory_interval: gradient steps between exploration rounds
        epsilon: off-policy exploration rate
        lr: learning rate
        device: device to train on
        verbose: print progress
    """
    d = gfn.d
    if replay_capacity is None:
        replay_capacity = max(int(0.01 * 2 ** d), 1000)

    gfn = gfn.to(device)
    isc_model = isc_model.to(device)
    nn.Module.train(isc_model, False)  # Can't call .eval() because ISCModel overrides .train()

    optimizer = torch.optim.Adam(gfn.parameters(), lr=lr)
    replay = ReplayBuffer(replay_capacity)

    # Cache rewards for visited masks
    reward_cache = {}

    def get_reward(mask):
        key = tuple(mask.cpu().int().tolist())
        if key not in reward_cache:
            reward_cache[key] = compute_reward(
                isc_model, context_features, mask.unsqueeze(0), task_idx
            ).item()
        return reward_cache[key]

    losses = []

    for step in range(n_gradient_steps):
        # Sample new trajectories periodically
        if step % trajectory_interval == 0:
            transitions, terminal_masks = gfn.sample_trajectories(
                n_trajectories, epsilon=epsilon
            )
            replay.add(transitions)
            if verbose and step % (trajectory_interval * 10) == 0:
                print(f"Step {step}/{n_gradient_steps}, "
                      f"replay size: {len(replay)}, "
                      f"loss: {np.mean(losses[-100:]) if losses else 0:.4f}")

        if len(replay) < batch_size:
            continue

        # Sample from replay buffer
        parent_masks, actions, child_masks = replay.sample(batch_size)
        parent_masks = parent_masks.to(device)
        child_masks = child_masks.to(device)

        # Compute rewards
        parent_rewards = torch.tensor(
            [get_reward(m) for m in parent_masks], device=device
        )
        child_rewards = torch.tensor(
            [get_reward(m) for m in child_masks], device=device
        )

        # Compute loss and update
        loss = compute_detailed_balance_loss(
            gfn, parent_masks, actions, child_masks,
            parent_rewards, child_rewards
        )

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        losses.append(loss.item())

    return losses
