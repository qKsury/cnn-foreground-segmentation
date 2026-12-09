from pathlib import Path
from PIL import Image
from statistics import mean, median, pstdev

def dock_stat(path):
    path_to_imgs = Path(path).glob("*.*")
    all_width = []
    all_height = []
    for path_img in path_to_imgs:
        with Image.open(path_img) as img:
            width, height = img.size
            all_width.append(width)
            all_height.append(height)
    return (f'Минимальная ширина -> {min(all_width)} Минимальная высота -> {min(all_height)} \n'
            f'Максимальная ширина -> {max(all_width)} Максимальная высота -> {max(all_height)} \n'
            f' Средняя ширина -> {mean(all_width):.2f} Средняя высота -> {mean(all_height):.2f} \n'
            f' Медианная ширина -> {median(all_width)} Медианная высота -> {median(all_height)} \n'
            f'Стандартное отклонение ширины -> {pstdev(all_width):.2f} Стандартное отклонение высоты ->{pstdev(all_height):.2f}')

print(dock_stat("data/DUTS-TR/DUTS-TR-Image"))