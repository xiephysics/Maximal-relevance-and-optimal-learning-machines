import numpy as np
from sklearn.linear_model import LogisticRegression
import torch
import torchvision.datasets
import torchvision.models
import torchvision.transforms

from rbm import RBM


########## CONFIGURATION ##########
BATCH_SIZE = 1
VISIBLE_UNITS = 784  # 28 x 28 images
HIDDEN_UNITS = 100
CD_K = 2
EPOCHS = 10

DATA_FOLDER = 'data/mnist'

CUDA = torch.cuda.is_available()
CUDA_DEVICE = 0

if CUDA:
    torch.cuda.set_device(CUDA_DEVICE)


########## LOADING DATASET ##########
print('Loading dataset...')

train_dataset = torchvision.datasets.MNIST(root=DATA_FOLDER, train=True, transform=torchvision.transforms.ToTensor(), download=True)
train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=BATCH_SIZE)



########## TRAINING RBM ##########
print('Training RBM...')

rbm = RBM(VISIBLE_UNITS, HIDDEN_UNITS, CD_K, use_cuda=CUDA)

whole_energyh = []
epoch_energyh = []
for epoch in range(EPOCHS):
    for batch, _ in train_loader:
        energyh_number = 0
        batch = batch.view(len(batch), VISIBLE_UNITS)  # flatten input data

        if CUDA:
            batch = batch.cuda()

        batch_energyh = rbm.contrastive_divergence(batch)
        
        energyh_number += batch_energyh

        epoch_energyh.append(energyh_number)

    whole_energyh.append(epoch_energyh)


