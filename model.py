import torch
import torch.nn as nn

class SignModel(nn.Module):

    def __init__(self,input_size,num_classes):

        super().__init__()

        encoder = nn.TransformerEncoderLayer(
            d_model=input_size,
            nhead=8,
            batch_first=True
        )

        self.transformer = nn.TransformerEncoder(encoder,2)

        self.lstm = nn.LSTM(
            input_size,
            256,
            batch_first=True,
            bidirectional=True
        )

        self.attention = nn.Sequential(
            nn.Linear(512,128),
            nn.Tanh(),
            nn.Linear(128,1)
        )

        self.dropout = nn.Dropout(0.5)

        self.fc = nn.Linear(512,num_classes)

    def forward(self,x):

        x = self.transformer(x)

        out,_ = self.lstm(x)

        attn = self.attention(out)

        attn = torch.softmax(attn,dim=1)

        context = (attn*out).sum(dim=1)

        context = self.dropout(context)

        return self.fc(context)