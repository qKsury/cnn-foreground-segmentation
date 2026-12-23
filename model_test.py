from model import ZeffirusSon, ZeffirusSonsBrotherVGG16BN
from model_output import get_visual_good_output
from torchvision import torch
from pathlib import Path
from PIL import Image
from torchvision.transforms import ToTensor

img_to_tensor = ToTensor()

ZeffirusSon = ZeffirusSonsBrotherVGG16BN()
ZeffirusSon.load_state_dict(torch.load('weights/zeffirusVGG.pth'))
ZeffirusSon.eval()

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
ZeffirusSon.to(device)



print("Рабочая папка:", Path.cwd())
print("Результаты ожидаются здесь:", Path("output").resolve())

cnt = 0
for img in Path('data/DUTS-TE/DUTS-TE-Image').glob('*.jpg'):
    print("Обрабатываю:", img)
    get_visual_good_output(ZeffirusSon, img)
    print("Сохранение завершено")
    cnt += 1
    if cnt == 10:
        break