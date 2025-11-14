import torch.nn as nn
import timm
import torch
from torchinfo import summary
import torch.nn.functional as F

class ConvBlock(nn.Module):

    def __init__(self, in_c, out_c):
        super().__init__()

        self.model = nn.Sequential(
                nn.Conv2d(in_c, out_c, kernel_size=3, padding=1),
                nn.BatchNorm2d(out_c),
                nn.ReLU(),
                nn.Conv2d(out_c, out_c, kernel_size=3, padding=1),
                nn.BatchNorm2d(out_c),
                nn.ReLU())

    def forward(self, entrada):
        return self.model(entrada)

class DecorderBlock1(nn.Module):

    def __init__(self, in_c, out_c, dropout=0.1):
        super().__init__()

        self.deconvBlock = nn.Upsample(scale_factor=2, mode='bilinear')
        self.conv = ConvBlock(out_c+out_c, out_c)
        self.drop = nn.Dropout(dropout)

    def forward(self, entrada, skip):
        x = self.deconvBlock(entrada)
        x = torch.cat([x, skip], axis=1)
        x = self.conv(x)

        return x

class DecorderBlock(nn.Module):

    def __init__(self, in_c, out_c):
        super().__init__()

        self.deconvBlock = nn.ConvTranspose2d(in_c-out_c, in_c-out_c, kernel_size=2, stride=2, padding=0)
        # self.deconvBlock = nn.Upsample(scale_factor=2, mode='bilinear')
        self.conv = nn.Sequential(nn.Conv2d(in_c, out_c, kernel_size=3, padding=1),
                                    nn.BatchNorm2d(out_c),
                                    nn.ReLU())

    def forward(self, entrada: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.deconvBlock(entrada)
        x = torch.cat([x, skip], axis=1)
        x = self.conv(x)

        return x

class LastDecorderBlock(nn.Module):

    def __init__(self, in_c, out_c):
        super().__init__()

        self.deconvBlock = nn.ConvTranspose2d(in_c, out_c, kernel_size=2, stride=2, padding=0)
        # self.deconvBlock = nn.Upsample(scale_factor=2, mode='bilinear')
        self.conv = nn.Sequential(nn.Conv2d(out_c, out_c, kernel_size=3, padding=1),
                                    nn.BatchNorm2d(out_c),
                                    nn.ReLU())

    def forward(self, entrada: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = torch.cat([entrada, skip], axis=1)
        x = self.deconvBlock(x)
        x = self.conv(x)

        return x

class SegHEAD(nn.Module):

    def __init__(self, in_c, out_c, num_classes):
        super().__init__()

        self.deconvBlock = nn.ConvTranspose2d(in_c, in_c, kernel_size=2, stride=2, padding=0)
        # self.deconvBlock = nn.Upsample(scale_factor=2, mode='bilinear')
        self.conv1 = nn.Sequential(nn.Conv2d(in_c, out_c, kernel_size=3, padding=1),
                                    nn.BatchNorm2d(out_c),
                                    nn.ReLU())
        self.conv2 = nn.Sequential(nn.Conv2d(out_c, num_classes, kernel_size=1, padding=0),
                                    nn.BatchNorm2d(num_classes))
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:        
        
        x = self.deconvBlock(x)
        x = self.conv1(x)
        x = self.conv2(x)

        return x

class ResUnet(nn.Module):

    def __init__(self):
        super(ResUnet, self).__init__()

        model = timm.create_model('resnet18', pretrained=True)
        model = list(model.children())

        self.b0 = nn.Sequential(model[0],model[1],model[2], model[3])
        self.b1 = model[4]
        self.b2 = model[5]
        self.b3 = model[6]
        self.b4 = model[7]

        self.up4 = DecorderBlock(768, 256)
        self.up3 = DecorderBlock(384, 128)
        self.up2 = DecorderBlock(192, 64)
        self.up1 = LastDecorderBlock(128, 64)
        self.seg = SegHEAD(64, 16, 1)

        self.d4 = DecorderBlock(768, 256)
        self.d3 = DecorderBlock(384, 128)
        self.d2 = DecorderBlock(192, 64)
        self.d1 = LastDecorderBlock(128, 64)
        self.dseg = SegHEAD(64, 16, 1)

    def forward(self, x: torch.Tensor):
        
        s0 = self.b0(x)
        s1 = self.b1(s0)
        s2 = self.b2(s1)
        s3 = self.b3(s2)
        s4 = self.b4(s3)

        d = self.up4(s4, s3)
        d = self.up3(d, s2)
        d = self.up2(d, s1)
        d = self.up1(d, s0)
        x1 = self.seg(d)

        d = self.d4(s4, s3)
        d = self.d3(d, s2)
        d = self.d2(d, s1)
        d = self.d1(d, s0)
        x2 = self.dseg(d)

        return x1, x2

if __name__ == '__main__':

    model = ResUnet()

    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model.to(device)

    summary(model, (65, 3, 256, 256), device=device, depth=5)
 
