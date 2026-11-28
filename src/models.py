"""Architectures extracted from adni-gan-2-a-4 and TriplePath-Clinical-Alpha-GAN."""
import torch
from torch import nn

class Generator3D(nn.Module):
    def __init__(self):
        super().__init__()
        def down(i,o):
            return nn.Sequential(nn.Conv3d(i,o,4,2,1), nn.BatchNorm3d(o),
                                 nn.LeakyReLU(0.2, inplace=True))
        def up(i,o):
            return nn.Sequential(nn.ConvTranspose3d(i,o,4,2,1), nn.BatchNorm3d(o),
                                 nn.ReLU(inplace=True))
        self.d1 = down(1,32); self.d2 = down(32,64); self.d3 = down(64,128)
        self.u1 = up(128,64); self.u2 = up(128,32); self.u3 = up(64,16)
        self.final = nn.Sequential(nn.Conv3d(16,1,3,padding=1), nn.Tanh())
    def forward(self, x):
        e1 = self.d1(x); e2 = self.d2(e1); e3 = self.d3(e2)
        d1 = self.u1(e3)
        d2 = self.u2(torch.cat([d1,e2], dim=1))
        d3 = self.u3(torch.cat([d2,e1], dim=1))
        return self.final(d3)

class Discriminator3D(nn.Module):
    """Conditional discriminator from historical training notebook."""
    def __init__(self):
        super().__init__()
        def block(i,o,bn=True):
            layers = [nn.Conv3d(i,o,4,2,1)]
            if bn:
                layers.append(nn.BatchNorm3d(o))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return nn.Sequential(*layers)
        self.model = nn.Sequential(block(2,32,False), block(32,64),
                                   block(64,128), nn.Conv3d(128,1,4,2,1))
    def forward(self, current, other):
        return self.model(torch.cat([current, other], dim=1))

class ResBlock3D(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv3d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm3d(channels), nn.ReLU(inplace=True),
            nn.Conv3d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm3d(channels))
        self.relu = nn.ReLU(inplace=True)
    def forward(self, x):
        return self.relu(x + self.block(x))

class DualPathAlzheimerCNN(nn.Module):
    """Global 96x96x64, coordinate-local 48x48x48 and eight clinical features."""
    def __init__(self, num_classes=3):
        super().__init__()
        self.full_path = nn.Sequential(
            nn.Conv3d(1,16,3,padding=1,bias=False),
            nn.BatchNorm3d(16), nn.ReLU(inplace=True), nn.MaxPool3d(2),
            nn.Conv3d(16,32,3,padding=1,bias=False),
            nn.BatchNorm3d(32), nn.ReLU(inplace=True), ResBlock3D(32), nn.MaxPool3d(2),
            nn.Conv3d(32,64,3,padding=1,bias=False),
            nn.BatchNorm3d(64), nn.ReLU(inplace=True), ResBlock3D(64), nn.MaxPool3d(2),
            nn.Dropout3d(0.1), nn.AdaptiveAvgPool3d(1))
        self.crop_path = nn.Sequential(
            nn.Conv3d(1,32,3,padding=1,bias=False),
            nn.BatchNorm3d(32), nn.ReLU(inplace=True), ResBlock3D(32), nn.MaxPool3d(2), nn.Dropout3d(0.1),
            nn.Conv3d(32,64,3,padding=1,bias=False),
            nn.BatchNorm3d(64), nn.ReLU(inplace=True), ResBlock3D(64), nn.MaxPool3d(2), nn.Dropout3d(0.15),
            nn.Conv3d(64,128,3,padding=1,bias=False),
            nn.BatchNorm3d(128), nn.ReLU(inplace=True), ResBlock3D(128), nn.MaxPool3d(2), nn.Dropout3d(0.2),
            nn.AdaptiveAvgPool3d(1))
        self.clin_branch = nn.Sequential(
            nn.Linear(8,64), nn.ReLU(inplace=True), nn.BatchNorm1d(64), nn.Dropout(0.3),
            nn.Linear(64,64), nn.ReLU(inplace=True))
        self.classifier = nn.Sequential(
            nn.Linear(256,256), nn.ReLU(inplace=True), nn.BatchNorm1d(256), nn.Dropout(0.5),
            nn.Linear(256,128), nn.ReLU(inplace=True), nn.Dropout(0.3),
            nn.Linear(128,num_classes))
    def forward(self, full_img, crop_img, clinical):
        f = self.full_path(full_img).flatten(1)
        c = self.crop_path(crop_img).flatten(1)
        cl = self.clin_branch(clinical)
        return self.classifier(torch.cat([f,c,cl], dim=1))
