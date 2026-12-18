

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
    mask_tensor = mask_tensor.squeeze(0)
    img_tensor = img_tensor.squeeze(0)

    mask_plus_img_tensor = make_mask_transparent(mask_tensor, img_tensor)

    output = Path('output')
    output.mkdir(parents=True, exist_ok=True)
    done_set = Path((output / f'{image_path.name}'))
    done_set.mkdir(parents=True, exist_ok=True)

    mask_img = to_pil_image(mask_tensor.cpu()).convert('L')
    mask_plus_img = to_pil_image(mask_plus_img_tensor.cpu()).convert('RGB')
    mask_img.save(done_set / f'{image_path.stem}__MASK.png')
    mask_plus_img.save(done_set / f'{image_path.stem}__MASK_ON_IMG.jpg')
    img.save(done_set / image_path.name)

