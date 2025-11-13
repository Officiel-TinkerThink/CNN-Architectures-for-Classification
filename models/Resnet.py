import torch
import torch.nn as nn
import torch.nn.functional as F

class Bottleneck(nn.Module):
  expansion = 4
  def __init__(self, in_channels, out_channels, i_downsample=None, stride=1):
    super().__init__()
    self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride)
    self.bn1 = nn.BatchNorm2d(out_channels)
    self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
    self.bn2 = nn.BatchNorm2d(out_channels)
    self.conv3 = nn.Conv2d(out_channels, out_channels * self.expansion, kernel_size=1)
    self.bn3 = nn.BatchNorm2d(out_channels * self.expansion)
    
    self.i_downsample = i_downsample
    self.stride = stride
    self.relu = nn.ReLU()

  def forward(self, x):
    identity = x.clone()
    
    x = self.relu(self.bn1(self.conv1(x)))
    x = self.relu(self.bn2(self.conv2(x)))

    x = self.conv3(x)
    x = self.bn3(x)

    # downsample if needed
    if self.i_downsample is not None:
      identity = self.i_downsample(identity)
    
    # add identity
    x += identity
    x = self.relu(x)
    return x
  
class Block(nn.Module):
  expansion = 1
  def __init__(self, in_channels, out_channels, i_downsample=None, stride=1):
    super().__init__()
    self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, stride=stride, bias=False)
    self.bn1 = nn.BatchNorm2d(out_channels)
    self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, stride=stride, bias=False)
    self.bn2 = nn.BatchNorm2d(out_channels)

    
    self.i_downsample = i_downsample
    self.stride = stride
    self.relu = nn.ReLU()

  def forward(self, x):
    identity = x.clone()
    
    x = self.relu(self.bn1(self.conv1(x)))
    x = self.relu(self.bn2(self.conv2(x)))

    # downsample if needed
    if self.i_downsample is not None:
      identity = self.i_downsample(identity)
    
    # add identity
    x += identity
    x = self.relu(x)
    return x


class ResNet(nn.Module):
  def __init__(self, ResBlock: nn.Module, layer_list, in_channels=3, num_classes=10, init_weights=True):
    super().__init__()
    self.relu = nn.ReLU(inplace=True)
    self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
    self.downnsample_in_channels = 64

    self.conv1 = nn.Conv2d(in_channels, self.downnsample_in_channels, kernel_size=7, stride=2, padding=3, bias=False)
    self.bn1 = nn.BatchNorm2d(self.downnsample_in_channels)

    self.layer1 = self._make_layer(ResBlock, layer_list[0], planes=64)
    self.layer2 = self._make_layer(ResBlock, layer_list[1], planes=128, stride=2)
    self.layer3 = self._make_layer(ResBlock, layer_list[2], planes=256, stride=2)
    self.layer4 = self._make_layer(ResBlock, layer_list[3], planes=512, stride=2)

    self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
    self.fc = nn.Linear(512 * ResBlock.expansion, num_classes)

    if init_weights:
      self._initialize_weights()

  def _initialize_weights(self):
    for m in self.modules():
      if isinstance(m, nn.Conv2d) or isinstance(m, nn.Linear):
        torch.nn.init.trunc_normal_(m.weight, mean=0, std=0.01, a=-2, b=2)
      elif isinstance(m, nn.BatchNorm2d):
        torch.nn.init.constant_(m.weight, 1)
        torch.nn.init.constant_(m.bias, 0)
  
  def _make_layer(self, ResBlock : nn.Module, blocks, planes, stride=1):
    ii_downsample = None
    layers = []

    if stride != 1 or self.downnsample_in_channels != planes * ResBlock.expansion:
      ii_downsample = nn.Sequential(
        nn.Conv2d(self.downnsample_in_channels, planes * ResBlock.expansion, kernel_size=1, stride=stride),
        nn.BatchNorm2d(planes * ResBlock.expansion)
      )

    layers.append(ResBlock(self.downnsample_in_channels, planes, i_downsample=ii_downsample, stride=stride))
    self.downnsample_in_channels = planes*ResBlock.expansion

    for i in range(blocks-1):
      layers.append(ResBlock(self.downnsample_in_channels, planes))
    
    return nn.Sequential(*layers)

  def forward(self, x):
    x = self.relu(self.bn1(self.conv1(x)))
    x = self.maxpool(x)

    x = self.layer1(x)
    x = self.layer2(x)
    x = self.layer3(x)
    x = self.layer4(x)

    x = self.avgpool(x)
    x = torch.flatten(x, 1)
    x = self.fc(x)
    return x

def ResNet50(in_channels=3, num_classes=10):
  return ResNet(Bottleneck, [3, 4, 6, 3], in_channels, num_classes)
    