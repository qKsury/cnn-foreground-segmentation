import torch
from torchmetrics import MetricCollection
from torchmetrics.classification import BinaryF1Score, BinaryPrecision, BinaryRecall


def create_metrics():
    return MetricCollection({
        'binary_precision': BinaryPrecision(),
        'binary_recall': BinaryRecall(),
        'binary_f1_score': BinaryF1Score(),
    })


def get_metrics_score(val_loader, model):
    device = next(model.parameters()).device
    metrics = create_metrics().to(device)

    model.eval()
    with torch.inference_mode():
        for images, masks in val_loader:
            probabilities = model(images.to(device)).sigmoid()
            metrics.update(probabilities > 0.5, masks.to(device) > 0.5)
    return metrics.compute()
