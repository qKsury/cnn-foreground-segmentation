

import torch
from pathlib import Path
from torchvision.transforms import ToTensor
from PIL import Image
from torchvision.transforms.functional import to_pil_image

img_to_tensor = ToTensor()


def make_mask_transparent(mask_tensor, img_tensor):
    mask_power = (1 - mask_tensor) * 0.8
    mask_on_img = img_tensor * (1 - mask_power) + mask_tensor * mask_power
    return mask_on_img

def get_visual_good_output(model, image_path):
    image_path = Path(image_path)
    img = Image.open(image_path).convert('RGB')
    img_tensor = img_to_tensor(img)

    device = next(model.parameters()).device
    img_tensor = img_tensor.to(device)
    model.eval()

    img_tensor = img_tensor.unsqueeze(0)
    with torch.no_grad():
        mask_tensor = model(img_tensor).sigmoid()
    output_dir = Path('output') / type(model).__name__
    save_visual_output(image_path, img_tensor.squeeze(0).cpu(), mask_tensor.squeeze(0).cpu(), output_dir)


def save_visual_output(image_path, img_tensor, mask_tensor, output_dir=Path('output'), *, target=None):
    done_set = output_dir / image_path.name
    done_set.mkdir(parents=True, exist_ok=True)

    overlay = make_mask_transparent(mask_tensor, img_tensor)
    to_pil_image(img_tensor).save(done_set / image_path.name)
    to_pil_image(mask_tensor).save(done_set / f'{image_path.stem}__MASK.png')
    to_pil_image(overlay).save(done_set / f'{image_path.stem}__MASK_ON_IMG.jpg')
    if target is not None:
        to_pil_image(target).save(done_set / f'{image_path.stem}__TARGET.png')
