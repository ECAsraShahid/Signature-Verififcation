import torch
import torch.nn as nn
import torch.nn.functional as F


class SiameseNetwork(nn.Module):

    def __init__(self):
        super(SiameseNetwork, self).__init__()

        self.cnn = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.flatten = nn.Flatten()

        self._to_linear = 0
        self._get_conv_output()

        self.fc = nn.Sequential(
            nn.Linear(self._to_linear, 128),
            nn.ReLU(),
            nn.Linear(128, 64)
        )


    def _get_conv_output(self):
        x = torch.randn(1, 1, 220, 155)
        x = self.cnn(x)
        x = self.flatten(x)
        self._to_linear =int(x.shape[1]) 


    def forward_once(self, x):
        x = self.cnn(x)
        x = self.flatten(x)
        x = self.fc(x)

        #  normalize embeddings
        x = F.normalize(x, p=2, dim=1)

        return x


    def forward(self, input1, input2):
        output1 = self.forward_once(input1)
        output2 = self.forward_once(input2)
        return output1, output2


if __name__ == "__main__":

    model = SiameseNetwork()

    img1 = torch.randn(1, 1, 220, 155)
    img2 = torch.randn(1, 1, 220, 155)

    out1, out2 = model(img1, img2)

    print(out1.shape)
    print(out2.shape)