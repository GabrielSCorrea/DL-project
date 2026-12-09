import torch
import torch.nn as nn

class LinearClassifier(nn.Module):

    def __init__(self, input_dim, num_classes=10):
        super().__init__()
        self.linear = nn.Linear(input_dim, num_classes)

    def forward(self, X):
        X = X.flatten(start_dim=1)
        return self.linear(X)

    @torch.no_grad()
    def predict(self, loader):
        was_training = self.training
        self.eval()
        device = next(self.parameters()).device
        preds = torch.cat([self(x.to(device)).argmax(-1).cpu() for x, _ in loader])
        self.train(was_training)
        return preds

class MLP(nn.Module):
    def __init__(self, input_dim=3 * 64 * 64, num_classes=10, hidden=(256,), activation=nn.ReLU, dropout=0.0):
        super().__init__()
        layers, dim = [nn.Flatten()], input_dim
        for h in hidden:                      
            layers += [nn.Linear(dim, h), activation(), nn.Dropout(dropout)]
            dim = h
        layers.append(nn.Linear(dim, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)

    @torch.no_grad()
    def predict(self, loader):
        was_training = self.training
        self.eval()
        device = next(self.parameters()).device
        preds = torch.cat([self(x.to(device)).argmax(-1).cpu() for x, _ in loader])
        self.train(was_training)
        return preds

class CNN(nn.Module):
    def __init__(self, in_channels=3, num_classes=10, hidden=(32, 64, 128), activation=nn.ReLU, dropout=0.0):
        super().__init__()
        layers, ch = [], in_channels
        for h in hidden:
            layers += [
                nn.Conv2d(ch, h, kernel_size=3, padding=1),
                nn.BatchNorm2d(h),
                activation(),
                nn.MaxPool2d(2),
                nn.Dropout2d(dropout),
            ]
            ch = h
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),    
            nn.Flatten(),                 
            nn.Linear(ch, num_classes),
        )

    def forward(self, x):              
        return self.classifier(self.features(x))

    @torch.no_grad()
    def predict(self, loader):
        was_training = self.training
        self.eval()
        device = next(self.parameters()).device
        preds = torch.cat([self(x.to(device)).argmax(-1).cpu() for x, _ in loader])
        self.train(was_training)
        return preds
