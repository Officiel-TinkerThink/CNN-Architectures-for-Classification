import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Union, cast

__all__ = [
    "VGG",
    "vgg11", "vgg13", "vgg16", "vgg19",
    "vgg11_bn", "vgg13_bn", "vgg16_bn", "vgg19_bn",
]

def _make_layers(vgg_cfg, in_channels=3, batch_norm=False):
  layers = nn.Sequential()
  for v in vgg_cfg:
    if v == 'M':
      layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
    else:
      v = cast(int, v)
      layers.append(nn.Conv2d(in_channels, v, kernel_size=3, padding=1))
      if batch_norm:
        layers.append(nn.BatchNorm2d(v))
        layers.append(nn.ReLU(inplace=True))
      else:
        layers.append(nn.ReLU(inplace=True))
      in_channels = v
  return layers

vgg_cfgs: Dict[str, List[Union[str, int]]] = {
    "vgg11": [64, "M", 128, "M", 256, 256, "M", 512, 512, "M", 512, 512, "M"],
    "vgg13": [64, 64, "M", 128, 128, "M", 256, 256, "M", 512, 512, "M", 512, 512, "M"],
    "vgg16": [64, 64, "M", 128, 128, "M", 256, 256, 256, "M", 512, 512, 512, "M", 512, 512, 512, "M"],
    "vgg19": [64, 64, "M", 128, 128, "M", 256, 256, 256, 256, "M", 512, 512, 512, 512, "M", 512, 512, 512, 512, "M"],
}

class VGG(nn.Module):
  def __init__(self, vgg_cfg, in_channels=3, batch_norm=False, num_classes=10):
    super().__init__()

    self.features = _make_layers(vgg_cfg, in_channels=in_channels, batch_norm=batch_norm)

    self.avgpool = nn.AdaptiveAvgPool2d((7, 7))
    self.classifier = nn.Sequential(
      nn.Linear(512 * 7 * 7, 4096),
      nn.ReLU(True),
      nn.Dropout(),
      nn.Linear(4096, 4096),
      nn.ReLU(True),
      nn.Dropout(),
      nn.Linear(4096, num_classes)
    )

    self._initialize_weights()

  def _initialize_weights(self):
    for module in self.modules():
      if isinstance(module, nn.Conv2d):
        nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
        if module.bias is not None:
          nn.init.constant_(module.bias, 0)
      elif isinstance(module, nn.BatchNorm2d):
        nn.init.constant_(module.weight, 1)
        nn.init.constant_(module.bias, 0)
      elif isinstance(module, nn.Linear):
        nn.init.normal_(module.weight, 0, 0.01)
        nn.init.constant_(module.bias, 0)

  def forward(self, x):
    x = self.features(x)
    x = self.avgpool(x)
    x = torch.flatten(x, 1)
    x = self.classifier(x)
    return x


def vgg11(**kwargs):
  return VGG(vgg_cfgs['vgg11'], **kwargs)

def vgg11_bn(**kwargs):
  return VGG(vgg_cfgs['vgg11'], batch_norm=True, **kwargs)

def vgg13(**kwargs):
  return VGG(vgg_cfgs['vgg13'], **kwargs)

def vgg13_bn(**kwargs):
  return VGG(vgg_cfgs['vgg13'], batch_norm=True, **kwargs)

def vgg16(**kwargs):
  return VGG(vgg_cfgs['vgg16'], **kwargs)

def vgg16_bn(**kwargs):
  return VGG(vgg_cfgs['vgg16'], batch_norm=True, **kwargs)

def vgg19(**kwargs):
  return VGG(vgg_cfgs['vgg19'], **kwargs)

def vgg19_bn(**kwargs):
  return VGG(vgg_cfgs['vgg19'], batch_norm=True, **kwargs)
