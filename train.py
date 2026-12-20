import torch
from torch.utils.data import random_split
from dataset import *
from torch.utils.data import DataLoader
from model import *
from time import perf_counter
from validation import validation
from pathlib import Path
from metrics import get_metrics_score


if torch.cuda.is_available():
    my_device = torch.device("cuda:0")
else:
    my_device = torch.device("cpu")

# Создаю 2 датасета, чтобы добавлять аугментацию только на обучающей части, и не трогать val
# пояснение строк 20 - 34

my_dataset_for_validation = ImageDataset('data/DUTS-TR/DUTS-TR-Image',
                         'data/DUTS-TR/DUTS-TR-Mask',
                          True, False)

my_dataset_for_train = ImageDataset('data/DUTS-TR/DUTS-TR-Image',
                         'data/DUTS-TR/DUTS-TR-Mask',
                          True, True)


train_len = int(len(my_dataset_for_train) * 0.8)
val_len = len(my_dataset_for_train) - train_len
data_for_train, NOT_USED = random_split(my_dataset_for_train, [train_len, val_len], generator=torch.Generator().manual_seed(777))
NOT_USED2, data_for_val = random_split(my_dataset_for_validation, [train_len, val_len], generator=torch.Generator().manual_seed(777))
del NOT_USED
del NOT_USED2




my_train_loader = DataLoader(data_for_train, batch_size = 4, shuffle=True, num_workers=4, pin_memory=True)
val_loader = DataLoader(data_for_val, batch_size = 4, shuffle=False, num_workers=4, pin_memory=True)


model1 = ZeffirusSon().to(my_device)
model2 = ZeffirusSonsBrotherVGG16BN().to(my_device)


my_criterion = nn.BCEWithLogitsLoss()
my_optimizer = torch.optim.AdamW(model2.parameters(), lr=0.001, weight_decay=0.01)


weights_dir = Path("weights")
weights_dir.mkdir(parents=True, exist_ok=True)

def train_model(model, train_loader, criterion, optimizer, device, epohas_cnt, use_validation=False, validation_loader=None):
    if use_validation and validation_loader is None:
        raise ValueError("Для валидации нужно передать validation_loader")

    best_val_loss = float("inf")  # чтобы сохранять только лучшие веса

    early_stop_reference = None # чтобы остановить обучение если модель застряла
    min_relative_improvement = 0.005
    patience = 3
    epoch_without_improvement = 0

    last_loss = None

    print('я развиваюсь')

    for epoha in range(epohas_cnt):
        model.train()
        full_error = 0.0
        cnt = 0
        start = perf_counter()

        for images, masks in train_loader:
            images = images.to(device)
            masks = masks.to(device)

            optimizer.zero_grad()

            prediction = model(images)

            loss = criterion(prediction, (masks > 0.5).float())


            loss.backward()

            optimizer.step()


            full_error += loss.item() * len(images)
            cnt += len(images)
            print(f"\rОбработано: {cnt}/{len(data_for_train)}", end="")

        full_error = full_error / cnt
        print("\r" + " " * 80 + "\r", end="")
        print(f'Время на эпоху {(perf_counter() - start):.2f}')


        if last_loss is None:
            print(f"Эпоха {epoha + 1}: loss = {full_error:.4f}")
        else:
            change_percent = ((last_loss - full_error) / last_loss) * 100
            print("\r" + " " * 80 + "\r", end="")
            if change_percent >= 0:
                print(
                    f"Эпоха {epoha + 1}: loss = {full_error:.4f} "
                    f"(↓ {abs(change_percent):.2f}%)"
                )
            else:
                print(
                    f"Эпоха {epoha + 1}: loss = {full_error:.4f} "
                    f"(↑ {abs(change_percent):.2f}%)"
                )

# часть с валидацией

        last_loss = full_error
        if use_validation:
            val_loss = validation(model, validation_loader, criterion, device)
            print(f"\nВалидационный loss: {val_loss:.4f}")

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(model.state_dict(), weights_dir / f"zeffirusVGG.pth")



            if val_loss == 0:
                print("Валидационный loss равен нулю — завершаем обучение")
                break

            if early_stop_reference is None:
                early_stop_reference = val_loss

            elif (early_stop_reference  - val_loss) / early_stop_reference < min_relative_improvement:
                epoch_without_improvement += 1
                if epoch_without_improvement == patience:
                    print(f"Early stopping: {patience} эпохи без улучшения минимум на 0,5%")
                    break

            elif (early_stop_reference  - val_loss) / early_stop_reference >= min_relative_improvement:
                epoch_without_improvement = 0
                early_stop_reference = val_loss

train_model(model2, my_train_loader, my_criterion, my_optimizer, my_device, epohas_cnt=50, use_validation=True, validation_loader=val_loader)

model2.load_state_dict(torch.load(weights_dir / f"zeffirusVGG.pth"))
print(get_metrics_score(val_loader, model2))


# Как переключить обучение на другую модель:
# 43–44: создай экземпляр нужного класса из model.py и перенеси его на my_device.
# 48: выбери модель в оптимизаторе
# 125 и 148: задай новое имя файла весов, одинаковое при сохранении и загрузке.
# 146: передай выбранную модель и её оптимизатор в train_model.
# 148–149: загрузи лучшие веса в ту же модель и передай её в get_metrics_score.
# По необходимости: измени batch_size в строках 39–40 и число эпох в строке 146.
