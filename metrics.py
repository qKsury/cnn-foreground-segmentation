import torch
from PIL import Image
from torchvision.transforms import ToTensor
from pathlib import Path
from torchmetrics.classification import BinaryPrecision, BinaryRecall,BinaryF1Score
from torchmetrics import MetricCollection



img_to_tensor = ToTensor()


def get_metrics_score(img_path, target_path, model):
    img_path = Path(img_path)
    img = Image.open(img_path).convert('RGB')
    img_tensor = img_to_tensor(img)

    target_path = Path(target_path)
    target = Image.open(target_path).convert('L')
    target_tensor = img_to_tensor(target)


    model.eval()
    device = next(model.parameters()).device
    img_tensor = img_tensor.to(device)
    target_tensor = target_tensor.to(device)

    img_tensor = (img_tensor > 0.5).float()
    target_tensor = (target_tensor > 0.5).float()

    metrics_for_every_pixel = MetricCollection({
        'precision': BinaryPrecision(),
        'recall': BinaryRecall(),
        'dice': BinaryF1Score(),})

    metrics_for_every_mask = MetricCollection({
        'precision': BinaryPrecision(),
        'recall': BinaryRecall(),
        'dice': BinaryF1Score(),
    })

    metrics_for_every_pixel.to(device)
    metrics_for_every_mask.to(device)

    with torch.inference_mode():
        img_tensor = img_tensor.unsqueeze(0)
        output = model(img_tensor).sigmoid()
        output = output.squeeze(0)
        metrics_for_every_pixel.update(output, target_tensor)
        metrics_for_every_mask.reset()
        metrics_for_every_mask.update(output, target_tensor)


        return metrics_for_every_pixel.compute(), metrics_for_every_mask.compute()



