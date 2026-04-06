import os
from PIL import Image

import torch
import torch.utils.data as data
import torchvision.transforms.v2 as tfs
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm



# 1. Выбор устройства (GPU)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)


# 2. Dataset
class CatsDogsDataset(data.Dataset):
    def __init__(self, path, transform=None):
        self.transform = transform
        self.samples = []

        classes = {"Cat": 0, "Dog": 1}

        for class_name in classes:
            class_path = os.path.join(path, class_name)
            for file in os.listdir(class_path):
                self.samples.append((
                    os.path.join(class_path, file),
                    classes[class_name]
                ))

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        
        try:
            img = Image.open(path).convert("RGB")
        except:
            # если файл битый — берём случайный другой
            return self.__getitem__(torch.randint(0, len(self.samples), (1,)).item())


        if self.transform:
            img = self.transform(img)

        return img, label

    def __len__(self):
        return len(self.samples)
    

# 3. Трансформации
transforms = tfs.Compose([
    tfs.Resize((64, 64)),  # важно для фиксированного размера
    tfs.ToImage(),
    tfs.ToDtype(torch.float32, scale=True),
    tfs.Normalize(mean=[0.5]*3, std=[0.5]*3)
])


# 4. Данные
dataset = CatsDogsDataset("data/PetImages", transform=transforms)

# делим на train/test (80/20)
train_size = int(0.8 * len(dataset))
test_size = len(dataset) - train_size

train_dataset, test_dataset = torch.utils.data.random_split(dataset, [train_size, test_size])

train_loader = data.DataLoader(train_dataset, batch_size=32, shuffle=True)
test_loader = data.DataLoader(test_dataset, batch_size=32, shuffle=False)

# 5. Модель
model = nn.Sequential(
    nn.Conv2d(3, 32, 3, padding=1),
    nn.ReLU(),
    nn.MaxPool2d(2),

    nn.Conv2d(32, 64, 3, padding=1),
    nn.ReLU(),
    nn.MaxPool2d(2),

    nn.Conv2d(64, 128, 3, padding=1),
    nn.ReLU(),
    nn.MaxPool2d(2),

    nn.Flatten(),
    nn.Linear(128 * 8 * 8, 128),
    nn.ReLU(),
    nn.Dropout(0.3),
    nn.Linear(128, 2)  # 2 класса
)

model = model.to(device) 


# 6. Оптимизация
optimizer = optim.Adam(model.parameters(), lr=0.001)
loss_function = nn.CrossEntropyLoss()

epochs = 5

# 7. Обучение
model.train()

for epoch in range(epochs):
    loss_mean = 0
    acc_mean = 0
    lm_count = 0

    model.train()
    train_tqdm = tqdm(train_loader, leave=True)

    for x_train, y_train in train_tqdm:
        x_train = x_train.to(device)
        y_train = y_train.to(device)

        outputs = model(x_train)
        loss = loss_function(outputs, y_train)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # ===== accuracy =====
        _, predicted = torch.max(outputs, 1)
        acc = (predicted == y_train).float().mean().item()

        # ===== усреднение =====
        lm_count += 1
        loss_mean += (loss.item() - loss_mean) / lm_count
        acc_mean += (acc - acc_mean) / lm_count

        train_tqdm.set_description(
            f"Epoch [{epoch+1}/{epochs}] loss={loss_mean:.4f} acc={acc_mean:.4f}"
        )


# 8. Сохранение модели
torch.save(model.state_dict(), "cats_dogs_model.pth")


# 9. Тестирование

model.eval()

correct = 0
total = 0

with torch.no_grad():
    for x_test, y_test in tqdm(test_loader):
        x_test = x_test.to(device)
        y_test = y_test.to(device)

        outputs = model(x_test)
        _, predicted = torch.max(outputs, 1)

        correct += (predicted == y_test).sum().item()
        total += y_test.size(0)

accuracy = correct / total
print("Test Accuracy:", accuracy)