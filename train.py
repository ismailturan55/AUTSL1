import torch
from torch.utils.data import DataLoader

from utils.dataset_loader import AUTSLDataset
from model import SignModel

train_set = AUTSLDataset("dataset/train/train.csv","dataset/train")
val_set = AUTSLDataset("dataset/val/val.csv","dataset/val")

train_loader = DataLoader(train_set,batch_size=4,shuffle=True)
val_loader = DataLoader(val_set,batch_size=4)

sample,_ = train_set[0]

input_size = sample.shape[1]

model = SignModel(input_size,10)

criterion = torch.nn.CrossEntropyLoss(label_smoothing=0.1)

optimizer = torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=1e-4)

epochs = 30

for epoch in range(epochs):

    model.train()

    total = 0

    for x,y in train_loader:

        optimizer.zero_grad()

        pred = model(x)

        loss = criterion(pred,y)

        loss.backward()

        optimizer.step()

        total += loss.item()

    print("Epoch",epoch,"Loss",total/len(train_loader))

torch.save(model.state_dict(),"models/model.pth")