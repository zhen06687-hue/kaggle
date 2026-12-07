"""Class-balanced Stage 4 fingerprint supervision and measured diagnostics.

The 4,263-bit mechanical target schema is unchanged.  Positive weighting is a
training recipe, not evidence of retrieval improvement: held-out AP/recall and
retrieval MRR must still be measured on the real fold.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def _aligned(logits, targets):
    if logits.ndim != 2 or logits.shape != targets.shape or logits.numel() == 0:
        raise ValueError("Fingerprint logits/targets must be nonempty aligned [B,bits]")
    if not torch.isfinite(logits).all() or not torch.isfinite(targets).all():
        raise ValueError("Fingerprint tensors must be finite")
    if not ((targets >= 0) & (targets <= 1)).all():
        raise ValueError("Fingerprint targets must lie in [0,1]")
    return logits.float(), targets.float()


def debiased_fingerprint_logits(logits, pos_weight=20.):
    """Undo the analytic weighted-BCE prior shift, not empirical calibration.

    Auxiliary similarity losses can change the optimum.  Any fitted calibration
    therefore needs an independent fold-training calibration split.
    """
    if not math.isfinite(pos_weight) or pos_weight <= 0:
        raise ValueError("Positive weight must be finite and positive")
    return logits.float() - math.log(pos_weight)


def weighted_fingerprint_loss(logits, targets, *, pos_weight=20., bce_weight=1.,
                              tanimoto_weight=1., cosine_weight=1.):
    logits, targets = _aligned(logits, targets)
    weights = (bce_weight, tanimoto_weight, cosine_weight)
    if (not math.isfinite(pos_weight) or pos_weight <= 0
            or any(not math.isfinite(w) or w < 0 for w in weights)
            or sum(weights) <= 0):
        raise ValueError("Fingerprint loss weights must be finite and nonnegative")
    bce = F.binary_cross_entropy_with_logits(logits, targets,
        pos_weight=logits.new_tensor(pos_weight))
    probability = logits.sigmoid()
    intersection = (probability * targets).sum(-1)
    union = probability.square().sum(-1) + targets.square().sum(-1) - intersection
    soft_tanimoto = (1 - (intersection + 1e-8) / (union + 1e-8)).mean()
    cosine = (1 - F.cosine_similarity(probability, targets, dim=-1, eps=1e-8)).mean()
    return {"loss": bce_weight * bce + tanimoto_weight * soft_tanimoto + cosine_weight * cosine,
        "weighted_bce": bce, "soft_tanimoto": soft_tanimoto, "soft_cosine": cosine}


def stage4_retrieval_loss(spectrum_embedding, molecule_embedding, fingerprint_logits,
        fingerprint_targets, *, identity_labels=None, hard_negative_embeddings=None,
        hard_negative_mask=None, temperature=.07, hard_weight=1., fingerprint_weight=1.,
        pos_weight=20., bce_weight=1., tanimoto_weight=1., cosine_weight=1.):
    """Symmetric contrastive loss with same-identity false negatives masked."""
    if (not math.isfinite(temperature) or temperature <= 0
            or not math.isfinite(hard_weight) or hard_weight < 0
            or not math.isfinite(fingerprint_weight) or fingerprint_weight <= 0):
        raise ValueError("Invalid retrieval objective weights")
    scores = spectrum_embedding.float() @ molecule_embedding.float().T / temperature
    b = spectrum_embedding.shape[0]
    if b < 1 or scores.shape != (b, b):
        raise ValueError("Aligned nonempty spectrum/molecular pairs are required")
    if identity_labels is not None:
        if identity_labels.shape != (b,):
            raise ValueError("One identity label is required per training window")
        duplicate = identity_labels[:, None] == identity_labels[None, :]
        duplicate.fill_diagonal_(False)
        scores = scores.masked_fill(duplicate, -torch.inf)
    targets = torch.arange(b, device=scores.device)
    contrastive = .5 * (F.cross_entropy(scores, targets) + F.cross_entropy(scores.T, targets))
    hard = scores.new_zeros(())
    if hard_negative_embeddings is not None:
        if hard_negative_embeddings.ndim != 3 or hard_negative_embeddings.shape[0] != b:
            raise ValueError("Hard negatives must be [B,K,embedding]")
        negatives = torch.einsum("bd,bkd->bk", spectrum_embedding.float(),
                                 hard_negative_embeddings.float())
        if hard_negative_mask is not None:
            if hard_negative_mask.shape != negatives.shape:
                raise ValueError("Hard negative mask is misaligned")
            negatives = negatives.masked_fill(~hard_negative_mask.bool(), -torch.inf)
        positive = (spectrum_embedding.float() * molecule_embedding.float()).sum(-1, keepdim=True)
        hard = F.cross_entropy(torch.cat((positive, negatives), -1) / temperature,
                               torch.zeros(b, dtype=torch.long, device=scores.device))
    fp = weighted_fingerprint_loss(fingerprint_logits, fingerprint_targets,
        pos_weight=pos_weight, bce_weight=bce_weight, tanimoto_weight=tanimoto_weight,
        cosine_weight=cosine_weight)
    retrieval = contrastive + hard_weight * hard
    weighted_fp = fingerprint_weight * fp["loss"]
    return {"loss": retrieval + weighted_fp, "retrieval_loss": retrieval,
        "info_nce": contrastive, "hard_negative": hard, "fingerprint_loss": weighted_fp,
        "fingerprint_weighted_bce": fp["weighted_bce"],
        "fingerprint_soft_tanimoto": fp["soft_tanimoto"],
        "fingerprint_soft_cosine": fp["soft_cosine"]}


def fingerprint_metrics(logits, targets, *, threshold=.5):
    """Sample AP and positive-bit recall; these are not molecule retrieval MRR."""
    logits, targets = _aligned(logits, targets)
    if not 0 < threshold < 1:
        raise ValueError("Fingerprint recall threshold must lie inside (0,1)")
    with torch.no_grad():
        positive = targets > .5
        predictions = logits.sigmoid() >= threshold
        true_positives = (positive & predictions).sum()
        total_positive, total_predicted = positive.sum(), predictions.sum()
        order = logits.argsort(dim=-1, descending=True, stable=True)
        ranked = positive.gather(-1, order).float()
        precision_at_rank = ranked.cumsum(-1) / torch.arange(1, ranked.shape[-1] + 1,
            device=ranked.device, dtype=torch.float32)
        ap = (ranked * precision_at_rank).sum(-1) / positive.sum(-1).clamp_min(1)
        return {"positive_bit_recall_at_half": float(true_positives / total_positive.clamp_min(1)),
            "positive_bit_precision_at_half": float(true_positives / total_predicted.clamp_min(1)),
            "sample_average_precision": float(ap.mean()),
            "positive_bits": int(total_positive), "predicted_positive_bits": int(total_predicted),
            "molecules_or_windows": logits.shape[0], "fingerprint_bits": logits.shape[1],
            "target_positive_fraction": float(positive.float().mean()),
            "predicted_positive_fraction": float(predictions.float().mean())}


def fingerprint_gradient_probe(losses, shared_parameter):
    """Measure two objective gradients on the same shared parameter before backward."""
    fp = torch.autograd.grad(losses["fingerprint_loss"], shared_parameter,
                             retain_graph=True, allow_unused=False)[0]
    retrieval = torch.autograd.grad(losses["retrieval_loss"], shared_parameter,
                                    retain_graph=True, allow_unused=False)[0]
    fp_norm, retrieval_norm = float(fp.float().norm()), float(retrieval.float().norm())
    return {"fingerprint_shared_gradient_l2": fp_norm,
        "retrieval_shared_gradient_l2": retrieval_norm,
        "fingerprint_to_retrieval_shared_gradient_ratio": fp_norm / max(retrieval_norm, 1e-12),
        "parameter": "spectrum.molecule_cls"}
