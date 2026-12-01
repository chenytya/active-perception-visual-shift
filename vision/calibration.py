"""Six-class metrics and validation-only scalar temperature calibration."""
import math
import numpy as np
import torch


def _inputs(logits, labels):
    x = torch.as_tensor(logits).detach().cpu().double().numpy()
    y = torch.as_tensor(labels).detach().cpu().numpy()
    if x.ndim != 2 or x.shape[1] != 6 or not len(x) or y.shape != (len(x),):
        raise ValueError('Expected nonempty Nx6 logits and N labels')
    if not np.isfinite(x).all() or not np.issubdtype(y.dtype, np.integer) or np.any((y < 0) | (y >= 6)):
        raise ValueError('Logits must be finite; integer labels must be in [0,5]')
    return x, y.astype(np.int64)


def _probabilities(x, temperature):
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError('temperature must be positive and finite')
    scaled = x / temperature
    shifted = scaled - scaled.max(axis=1, keepdims=True)
    log_probs = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
    return np.exp(log_probs), log_probs


def classification_metrics(logits, labels, temperature=1.0):
    """Return JSON-safe metrics; rows of the confusion matrix are true labels."""
    x, y = _inputs(logits, labels)
    probabilities, log_probabilities = _probabilities(x, temperature)
    predicted = probabilities.argmax(1)
    confidence = probabilities.max(1)
    correct = predicted == y
    matrix = np.zeros((6,6), dtype=np.int64)
    np.add.at(matrix, (y, predicted), 1)
    per_class = []
    for k in range(6):
        tp = int(matrix[k,k])
        support, count = int(matrix[k].sum()), int(matrix[:,k].sum())
        precision = tp/count if count else 0.0
        recall = tp/support if support else 0.0
        per_class.append(dict(class_index=k, support=support, predicted_count=count,
                              true_positive=tp, precision=precision, recall=recall,
                              f1=2*precision*recall/(precision+recall) if precision+recall else 0.0))
    bins = []
    ece = 0.0
    bin_ids = np.minimum((confidence * 15).astype(int), 14)
    for k in range(15):
        mask = bin_ids == k
        count = int(mask.sum())
        accuracy = float(correct[mask].mean()) if count else None
        mean_confidence = float(confidence[mask].mean()) if count else None
        if count:
            ece += count/len(y) * abs(accuracy-mean_confidence)
        bins.append(dict(lower=k/15,upper=(k+1)/15,count=count,
                         accuracy=accuracy,confidence=mean_confidence))
    return dict(num_samples=len(y),accuracy=float(correct.mean()),
                macro_f1=float(np.mean([r['f1'] for r in per_class])),
                nll=float(-log_probabilities[np.arange(len(y)),y].mean()), ece=ece,
                temperature=float(temperature),confusion_matrix=matrix.tolist(),
                per_class=per_class,reliability_bins=bins)


def fit_temperature(logits, labels):
    """Minimize validation NLL on T in [0.01,100]; never worsen baseline NLL.

    NLL is convex in inverse temperature. A bounded golden-section search avoids
    optimizer dependencies and unstable unconstrained parameter updates.
    """
    try:
        x,y = _inputs(logits, labels)
    except (ValueError, TypeError, RuntimeError):
        return 1.0
    def loss(inverse_temperature):
        _, logp = _probabilities(x, 1/inverse_temperature)
        return float(-logp[np.arange(len(y)),y].mean())
    left,right = .01,100.0
    ratio = (math.sqrt(5)-1)/2
    a,b = right-ratio*(right-left),left+ratio*(right-left)
    fa,fb = loss(a),loss(b)
    for _ in range(100):
        if fa < fb:
            right,b,fb = b,a,fa
            a = right-ratio*(right-left)
            fa = loss(a)
        else:
            left,a,fa = a,b,fb
            b = left+ratio*(right-left)
            fb = loss(b)
    candidates = [(loss(1.0),1.0),(fa,1/a),(fb,1/b),(loss(.01),100.0),(loss(100),.01)]
    finite = [(value,t) for value,t in candidates if math.isfinite(value)]
    return min(finite, key=lambda item:item[0])[1] if finite else 1.0
