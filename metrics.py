import torch
from PIL import Image
from torchvision.transforms import ToTensor
from pathlib import Path
from torchmetrics.classification import BinaryPrecision, BinaryRecall,BinaryF1Score
from torchmetrics import MetricCollection


img_to_tensor = ToTensor()


def get_metrics_score(val_loader, model):

    my_device = next(model.parameters()).device


    metrics = MetricCollection({
        'binary_precision': BinaryPrecision(),
        'binary_recall': BinaryRecall(),
        'binary_f1_score': BinaryF1Score(),
    })

    metrics.to(my_device)

    for imgs, masks in val_loader:
        imgs = imgs.to(my_device)
        masks = masks.to(my_device)
        masks = (masks > 0.5).to(my_device)
        model.eval()
        with torch.inference_mode():
            output = (model(imgs).sigmoid() > 0.5).float()
            metrics.update(output, masks)
    return metrics.compute()





