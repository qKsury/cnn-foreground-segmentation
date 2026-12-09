from time import perf_counter

# start = perf_counter()

from pathlib import Path
from  PIL import Image
from torch.utils.data import Dataset
from time import perf_counter
from torchvision.transforms import ToTensor
import torch
from torchvision.transforms import functional as TF


img_to_tensor = ToTensor()


def random_horizontal_flip(img_tensor, mask_tensor):
    if torch.rand(1) > 0.5:
        img_tensor = TF.hflip(img_tensor)
        mask_tensor = TF.hflip(mask_tensor)
        return img_tensor, mask_tensor
    else:
        return img_tensor, mask_tensor
# print("импорты", perf_counter() - start)


def get_coord_for_canvas(img, canvas_width = 400, canvas_height = 400):
    width, height = img.size
    if width > canvas_width or height > canvas_height:
        raise ValueError()
    left_border = (canvas_width - width) // 2
    top_border = (canvas_height - height) // 2
    return left_border, top_border



def put_img_to_canvas_and_make_tensor(img, mask, canvas_width = 400, canvas_height = 400):
    if img.size != mask.size:
        raise ValueError('изображение и маска разного размера ')


    left_border, top_border = get_coord_for_canvas(img, canvas_width, canvas_height)
    canvas_for_img = Image.new("RGB", (canvas_width, canvas_height), color=0)
    canvas_for_mask = Image.new("L", (canvas_width, canvas_height), color=0)
    canvas_for_img.paste(img, (left_border, top_border))
    canvas_for_mask.paste(mask, (left_border, top_border))


    tensor_canvas_img = img_to_tensor(canvas_for_img)
    tensor_canvas_mask = img_to_tensor(canvas_for_mask)
    return tensor_canvas_img, tensor_canvas_mask




class ImageDataset(Dataset):
    def __init__(self, img_path, mask_path, pad_to_canvas=False, augment = False):
        self.pad_to_canvas = pad_to_canvas
        self.augment = augment
        self.img_path = Path(img_path)
        self.mask_path = Path(mask_path)
        self.images = sorted(self.img_path.glob("*.jpg"))

        if not self.images:
            raise FileNotFoundError(f"No images found in {img_path}")

        self.masks = []
        for image_path in self.images:
            mask = self.mask_path / (image_path.stem + '.png')

            if not mask.exists():
                raise FileNotFoundError(f"Mask for {image_path} does not exist")
            self.masks.append(mask)
            
    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        image = Image.open(self.images[idx]).convert("RGB")
        mask = Image.open(self.masks[idx]).convert("L")
        match self.pad_to_canvas, self.augment:
            case (False, False):
                return img_to_tensor(image), img_to_tensor(mask)
            case (True, True):
                image, mask = put_img_to_canvas_and_make_tensor(image, mask)
                return random_horizontal_flip(image, mask)
            case (False, True):
                image = img_to_tensor(image)
                mask = img_to_tensor(mask)
                return random_horizontal_flip(image, mask)
            case (True, False):
                return put_img_to_canvas_and_make_tensor(image, mask)


#'data/DUTS-TR/DUTS-TR-Image'
#'data/DUTS-TR/DUTS-TR-Mask'
