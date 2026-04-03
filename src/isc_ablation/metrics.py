import torch


def get_binary_classification_metrics(predicted, targets, exclude_constant=True, mean=True):
    if exclude_constant:
        non_constant_mask = (targets.sum(dim=0) != 0) & (targets.sum(dim=0) != targets.shape[0])
        predicted = predicted[:, non_constant_mask]
        targets = targets[:, non_constant_mask]

    tp = (predicted & targets).sum(dim=0).float()
    fp = (predicted & ~targets).sum(dim=0).float()
    fn = (~predicted & targets).sum(dim=0).float()
    tn = ((~predicted) & (~targets)).sum(dim=0).float()

    sensitivity = tp / (tp + fn)
    specificity = tn / (tn + fp)
    arithmetic_mean = (sensitivity + specificity) / 2
    harmonic_mean = 2 * (sensitivity * specificity) / (sensitivity + specificity + 1e-8)
    geometric_mean = torch.sqrt(sensitivity * specificity)
    youden_j = sensitivity + specificity - 1

    if mean:
        tp = tp.mean().item()
        fp = fp.mean().item()
        fn = fn.mean().item()
        tn = tn.mean().item()
        sensitivity = sensitivity.mean().item()
        specificity = specificity.mean().item()
        arithmetic_mean = arithmetic_mean.mean().item()
        harmonic_mean = harmonic_mean.mean().item()
        geometric_mean = geometric_mean.mean().item()
        youden_j = youden_j.mean().item()

    return {
        'true_positives': tp,
        'false_positives': fp,
        'false_negatives': fn,
        'true_negatives': tn,
        'sensitivity': sensitivity,
        'specificity': specificity,
        'ss_arithmetic_mean': arithmetic_mean,
        'ss_harmonic_mean': harmonic_mean,
        'ss_geometric_mean': geometric_mean,
        'youden_j': youden_j
    }
