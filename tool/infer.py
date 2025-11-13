import torch
from torch.utils.data import DataLoader, Subset
from dataset.dataset import ImageNetDataset, Transform
from models.AlexNet import AlexNet
from models.VggNet import *
from tqdm import tqdm
import argparse

device = "cuda" if torch.cuda.is_available() else "cpu"

def infer(args):
  # loading the config

  # import dataset
  test_dataset = ImageNetDataset(csv_path="./dataset/imagewoof2/noisy_imagewoof.csv",
                                  root_dir="./dataset/imagewoof2",  
                                  transform=Transform(is_validation=True),
                                  is_validation=True)
  if args.debug:
    test_dataset = Subset(test_dataset, indices=[0])
  test_data_loader = DataLoader(test_dataset, batch_size=20, shuffle=True)

  # set the model
  model = AlexNet()
  model.eval()
  model.to(device)
  model.load_state_dict(torch.load("alexnet.pth", map_location=device))

  # infer
  with torch.no_grad():
    total = 0
    correct = 0
    for i, (images, labels) in enumerate(tqdm(test_data_loader)):
      images = images.to(device)
      labels = labels.to(device)
      outputs = model(images)
      _, predicted = torch.max(outputs.data, 1)
      total += labels.size(0)
      correct += (predicted == labels).sum().item()
  print(f"Accuracy of the model on the test images: {100 * correct / total:.4f}%")
  # calculate the statistics

if __name__ == '__main__':
  parser = argparse.ArgumentParser()
  parser.add_argument("--debug", action="store_true")
  args = parser.parse_args()
  infer(args)