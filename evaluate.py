import torch
from sklearn.metrics import confusion_matrix,f1_score
import seaborn as sns
import matplotlib.pyplot as plt

from utils.dataset_loader import AUTSLDataset
from model import SignModel
from torch.utils.data import DataLoader

test_set = AUTSLDataset("dataset/test/test.csv","dataset/test")

loader = DataLoader(test_set,batch_size=4)

sample,_ = test_set[0]

model = SignModel(sample.shape[1],10)

model.load_state_dict(torch.load("models/model.pth"))

y_true=[]
y_pred=[]

model.eval()

with torch.no_grad():

    for x,y in loader:

        out = model(x)

        pred = out.argmax(1)

        y_true += y.tolist()
        y_pred += pred.tolist()

cm = confusion_matrix(y_true,y_pred)

sns.heatmap(cm,annot=True)

plt.show()

print("F1:",f1_score(y_true,y_pred,average="macro"))