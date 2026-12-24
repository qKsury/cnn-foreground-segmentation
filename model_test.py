from pathlib import Path

import torch
from torch.utils.data import DataLoader

from dataset import ImageDataset
from metrics import create_metrics
from model import ZeffirusSisterU2Net, ZeffirusSonsBrotherVGG16BN, ZeffirusSon
from model_output import save_visual_output


def test_model(model, weights):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    model.load_state_dict(torch.load(weights, map_location=device, weights_only=True))
    model.eval()

    folder = Path('data/DUTS-TE-original')
    if isinstance(model, ZeffirusSisterU2Net):
        folder = Path('data/DUTS-TE')
    dataset = ImageDataset(folder / 'DUTS-TE-Image', folder / 'DUTS-TE-Mask', pad_to_canvas=True)
    test_loader = DataLoader(dataset, batch_size=4, shuffle=False)
    output_dir = Path('output') / type(model).__name__ / weights.stem / folder.name
    metrics = create_metrics().to(device)
    cnt = 0

    with torch.inference_mode():
        for images, masks in test_loader:
            predictions = model(images.to(device)).sigmoid()
            metrics.update(predictions > 0.5, masks.to(device) > 0.5)

            predictions = predictions.cpu()
            for i in range(len(images)):
                image_path = dataset.images[cnt]
                save_visual_output(image_path, images[i], predictions[i], output_dir, target=masks[i])
                cnt += 1
            print(f'Обработано: {cnt}/{len(dataset)}', end='\r')

    scores = metrics.compute()
    report = (
        f"Веса: {weights}\n"
        f"Выборка: {folder}\n"
        f"Обработано пар: {cnt}\n"
        f"Dice: {scores['binary_f1_score'].item():.4f}\n"
        f"Precision: {scores['binary_precision'].item():.4f}\n"
        f"Recall: {scores['binary_recall'].item():.4f}"
    )
    print('\n' + report)
    with open(output_dir / 'metrics.txt', 'w', encoding='utf-8') as file:
        file.write(report)


if __name__ == '__main__':
    test_model(ZeffirusSon(), Path('weights/zeffirus.pth'))
    test_model(ZeffirusSonsBrotherVGG16BN(), Path('weights/zeffirusVGG.pth'))
    test_model(ZeffirusSisterU2Net(), Path('weights/zeffirusU2Net_contin.pth'))
