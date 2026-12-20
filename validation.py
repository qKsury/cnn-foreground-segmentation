import torch



def validation(model, val_loader, criterion, device):
    model.eval()
    full_error = 0.0
    cnt = 0

    with torch.no_grad():
        for images, masks in val_loader:
            images = images.to(device)
            masks = masks.to(device)

            prediction = model(images)
            loss = criterion(prediction, (masks > 0.5).float())

            full_error += loss.item() * len(images)
            cnt += len(images)
            print(f"\rОбработано: {cnt}/{len(val_loader.dataset)} ", end="")

    full_error = full_error / cnt
    return full_error


