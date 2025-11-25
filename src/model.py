import torch.nn as nn
import torch.nn.functional as F


class ProjectileMLP(nn.Module):
    def __init__(self):
        super(ProjectileMLP, self).__init__()
        self.hidden1 = nn.Linear(4, 128)
        self.hidden2 = nn.Linear(128, 256)
        self.hidden3 = nn.Linear(256, 128)
        self.hidden4 = nn.Linear(128, 64)
        self.output = nn.Linear(64, 2)

        self.dropout = nn.Dropout(0.2)

    def forward(self, x):
        x = self.hidden1(x)
        x = F.gelu(x)
        x = self.dropout(x)

        x = self.hidden2(x)
        x = F.gelu(x)
        x = self.dropout(x)

        x = self.hidden3(x)
        x = F.gelu(x)
        x = self.dropout(x)

        x = self.hidden4(x)
        x = F.gelu(x)
        x = self.dropout(x)

        x = self.output(x)
        return x
