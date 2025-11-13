import torch
import torch.nn as nn
from dataset.dataset import ImageNetDataset, Transform
from models.AlexNet import AlexNet
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torch.optim.lr_scheduler import StepLR
from models.VggNet import *
from models.GoogLeNet import GoogLeNet
from models.Resnet import ResNet50
import argparse
from tqdm import tqdm
import yaml
import os

device = "cuda" if torch.cuda.is_available() else "cpu"

def train(args):
  with open(args.config_path, 'r') as f:
    try:
      config = yaml.safe_load(f)
    except yaml.YAMLError as exc:
      print(exc)

  dataset_config = config['dataset_params']
  model_config = config['model_params']
  train_config = config['train_params']

  # set random seed for reproducibility
  seed = train_config['seed']
  torch.manual_seed(seed)
  if device == 'cuda':
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
  num_epochs = train_config['num_epochs']
  # import dataset
  train_dataset = ImageNetDataset(csv_path=dataset_config['ann_path'],
                                  root_dir=dataset_config['im_path'],  
                                  transform=Transform(is_validation=False),
                                  is_validation=False)
  val_dataset = ImageNetDataset(csv_path=dataset_config['ann_path'],
                                  root_dir=dataset_config['im_path'],  
                                  transform=Transform(is_validation=True),
                                  is_validation=True)  
  if args.debug:
    train_dataset = Subset(train_dataset, indices=[0])
    val_dataset = Subset(val_dataset, indices=[0])
    num_epochs = 1

  train_data_loader = DataLoader(train_dataset, batch_size=train_config['batch_size'], shuffle=True)
  val_data_loader = DataLoader(val_dataset, batch_size=train_config['batch_size'], shuffle=True)

  # set the model
  if args.model == "alexnet":
    model = AlexNet(in_channels=model_config['im_channels'],
                    num_classes=dataset_config['num_classes'])
  elif args.model == "vgg11":
    model = vgg11(in_channels=model_config['im_channels'],
                  num_classes=dataset_config['num_classes'])
  elif args.model == "vgg11_bn":
    model = vgg11_bn(in_channels=model_config['im_channels'],
                     num_classes=dataset_config['num_classes'])
  elif args.model == "vgg13":
    model = vgg13(in_channels=model_config['im_channels'],
                  num_classes=dataset_config['num_classes'])
  elif args.model == "vgg13_bn":
    model = vgg13_bn(in_channels=model_config['im_channels'],
                     num_classes=dataset_config['num_classes'])
  elif args.model == "vgg16":
    model = vgg16(in_channels=model_config['im_channels'],
                  num_classes=dataset_config['num_classes'])
  elif args.model == "vgg16_bn":
    model = vgg16_bn(in_channels=model_config['im_channels'],
                     num_classes=dataset_config['num_classes'])
  elif args.model == "vgg19":
    model = vgg19(in_channels=model_config['im_channels'],
                  num_classes=dataset_config['num_classes'])
  elif args.model == "vgg19_bn":
    model = vgg19_bn(in_channels=model_config['im_channels'],
                     num_classes=dataset_config['num_classes'])
  elif args.model == "googlenet":
    model = GoogLeNet(in_channels=model_config['im_channels'],
                      num_classes=dataset_config['num_classes'])
  elif args.model == "resnet":
    model = ResNet50(in_channels=model_config['im_channels'],
                   num_classes=dataset_config['num_classes'])
  model.to(device)

  if not os.path.exists(train_config['task_name']):
    os.mkdir(train_config['task_name'])
  # set the loss function
  loss_fn = nn.CrossEntropyLoss()
  # set the optimizer
  optimizer = torch.optim.SGD(model.parameters(),
                              lr=train_config['lr'],
                              momentum=train_config['momentum'],
                              weight_decay=train_config['weight_decay'])
  # train the model
  for i in range(num_epochs):
    train_losses = []
    model.train()
    train_accuracies = []
    for images, labels in tqdm(train_data_loader):
      images = images.to(device)
      labels = labels.to(device)
      optimizer.zero_grad()
      outputs = model(images)
      # get the accuracy
      if args.model == "googlenet":
        outputs, aux1, aux2 = outputs
        loss = loss_fn(outputs, labels) + 0.3 * (loss_fn(aux1, labels) + loss_fn(aux2, labels))
      else:
        loss = loss_fn(outputs, labels)
      probs = F.softmax(outputs, dim=1)
      _, predicted = torch.max(probs.data, 1)
      train_accuracies.append((predicted == labels).sum().item() / labels.size(0))
      loss.backward()
      optimizer.step()
      train_losses.append(loss.item())
    train_loss = round(sum(train_losses) / len(train_losses), 4)
    train_acc = round(sum(train_accuracies) / len(train_accuracies), 4)
  # evaluate the model
    model.eval()
    with torch.no_grad():
      val_losses = []
      val_accuracies = []
      for images, labels in tqdm(val_data_loader):
        images = images.to(device)
        labels = labels.to(device)
        # models output the logits
        outputs = model(images)
        # get the loss
        val_loss = loss_fn(outputs, labels)
        # get the accuracy
        probs = F.softmax(outputs, dim=1)
        _, predicted = torch.max(probs.data, 1)
        val_accuracies.append((predicted == labels).sum().item() / labels.size(0))
        val_losses.append(val_loss.item())
    val_loss = round(sum(val_losses) / len(val_losses), 4)
    val_acc = round(sum(val_accuracies) / len(val_accuracies), 4)
    text = f"Epoch {i+1} Train -- Loss: {train_loss}, Acc: {train_acc}; Val -- Loss: {val_loss}, Acc: {val_acc}"
    print(text)
    # save the model
    torch.save(model.state_dict(), os.path.join(train_config['task_name'], train_config['ckpt_name']))
  print("Training completed")

if __name__ == "__main__":
  parser = argparse.ArgumentParser()
  parser.add_argument("--model", type=str, default="alexnet", choices=["resnet", 'googlenet', "alexnet", "vgg11", "vgg11_bn", "vgg13", "vgg13_bn", "vgg16", "vgg16_bn", "vgg19", "vgg19_bn"])
  parser.add_argument("--config_path", type=str, default="config/alexnet_runner.yaml")
  parser.add_argument("--debug", action="store_true")
  args = parser.parse_args()
  train(args)
