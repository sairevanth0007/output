import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class AirBlock(nn.Module):
    def __init__(self, in_channels, out_channels, groups=1, ratio=2):
        super(AirBlock, self).__init__()
        mid_channels = out_channels // ratio
        self.conv1 = nn.Conv2d(in_channels, mid_channels, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(mid_channels)
        self.pool = nn.MaxPool2d(3, 1, 1)
        self.conv2 = nn.Conv2d(mid_channels, mid_channels, 3, groups=groups, bias=False)
        self.bn2 = nn.BatchNorm2d(mid_channels)
        self.conv3 = nn.Conv2d(mid_channels, out_channels, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.pool(x)
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.interpolate(x, scale_factor=2, align_corners=True, mode='bilinear')
        x = self.bn3(self.conv3(x))
        return self.sigmoid(x)

class AirNeXtUnit(nn.Module):
    def __init__(self, in_c, out_c, stride, cardinality, bottle neck_w, ratio):
        super(AirNeXtUnit, self).__init__()
        mid_c = out_c //4
        D = int(math.floor(mid_c * (bottle_neck_w /64)))
        group_w = cardinality * D
        self.attn = (stride == 1 and mid_c < 512)
        self.conv1 = nn.Conv2d(in_c, group_w, 1)
        self.conv2 = nn.Conv2d(group_w, group_w, 3, stride, 1, groups=group_w)
        self.conv3 = nn.Conv2d(group_w, out_c, 1)
        if self.attn:
            self.att = AirBlock(in_c, group_w, group_w//ratio, ratio)
        self.id = (in_c != out_c) or (stride !=1)
        if self.id:
            self.id_conv = nn.Conv2d(in_c, out_c, 1, stride)

    def forward(self, x):
        identity = self.id_conv(x) if self.id else x
        x = F.relu(self.conv1(x))
        x = self.conv2(x)
        if self.attn:
            attn = self.att(x)
            x = x * attn
        x = self.conv3(x)
        x += identity
        x = F.relu(x)
        return x

class Net(nn.Module):
    def __init__(self, in_s, out_s, p, dev):
        super(Net, self).__init__()
        self.dev = dev
        c, h, w = in_s
        ch = [64, 64, 64], [128,128,128], [256,256,256,512], [512,512,512,512][0]
        self.cards = 32; self.bneck =4; self.ratio=2
        self.feats = nn.Sequential(
            nn.Conv2d(c, 64, 7, 2,3),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(3,2,1)
        )
        in_c = 64
        for i, stack in enumerate([[64,64,64], [128,128,128], [256,256,256,512], [512,512,512,512]]):
            blk = nn.Sequential()
            s = 2 if i !=0 else 1
            for j,oc in enumerate(stack):
                sc = 2 if j==0 and i>0 else s
                blk.add_module(f'unit{j+1}', AirNeXtUnit(in_c, oc, sc, self.cards, self.bneck, self.ratio))
                in_c = oc
            self.feats.add_module(f'stage{i+1}', blk)
        self.feats.add_module('pool', nn.AdaptiveAvgPool2d(1))
        self.head = nn.Linear(in_c, out_s)

    def forward(self, x):
        x = self.feats(x)
        x = x.view(x.size(0), -1)
        return self.head(x)

    def train_setup(self, p):
        self.to(self.dev)
        self.crit = nn.CrossEntropyLoss()
        self.opt = torch.optim.Adam(self.parameters(), p['lr'], weight_decay=1e-4)
        self.sched = torch.optim.lr_step.StepLR(self.opt, 5, 0.5)

    def learn(self, data):
        self.train()
        for xb, yb in data:
            xb, yb = xb.to(self.dev), yb.to(self.dev)
            self.opt.zero_grad()
            out = self(xb)
            loss = self.crit(out, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.opt.step()
        self.sched.step()