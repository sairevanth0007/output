import torch
import torch.nn as nn

class SimpleCNN(nn.Module):

    def __init__(self, in_shape, out_shape, prm, device):
        super(SimpleCNN, self).__init__()
        self.device = device
        self.learning_rate = prm['lr']
        self.momentum = prm['momentum']
        self.features = nn.Sequential(nn.Conv2d(in_shape[1], 32, kernel_size=3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(64, 128, kernel_size=3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2))
        self.classifier = nn.Linear(128 * 8 * 8, out_shape[0])

    def train_setup(self):
        self.to(self.device)
        self.criterion = nn.CrossEntropyLoss().to(self.device)
        self.optimizer = torch.optim.SGD(self.parameters(), lr=self.learning_rate, momentum=self.momentum)

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

    def learn(self, inputs, labels):
        self.train()
        self.optimizer.zero_grad()
        outputs = self(inputs)
        loss = self.criterion(outputs, labels)
        loss.backward()
        nn.utils.clip_grad_norm_(self.parameters(), 3)
        self.optimizer.step()
        return loss.item()

    def evaluate(self, inputs, labels):
        self.eval()
        with torch.no_grad():
            outputs = self(inputs)
            loss = self.criterion(outputs, labels)
            _, preds = torch.max(outputs, 1)
            correct = (preds == labels).sum().item()
            total = labels.size(0)
            return (loss.item(), correct, total)