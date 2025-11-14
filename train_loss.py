import time
import os

from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchinfo import summary

from data import DriveDataset
from loss import DiceBCELossSigmoid

from resnet_model import ResUnet
from utils import loadData, seeding, epoch_time
import matplotlib.pyplot as plt
from tqdm import tqdm

class Trainer():

    def __init__(self, train, validation, base_results, trial_number):

        self.base_results = base_results
        self.model = ResUnet()
        self.trial_number = trial_number
        """ Seeding """
        seeding(42)

        """ Dataset and loader """
        self.train_dataset = DriveDataset(train, 1)
        self.valid_dataset = DriveDataset(validation, 1)

        data_str = f"Dataset Segmentation Size:\nTrain: {self.train_dataset.n_samples} - Valid: {self.valid_dataset.n_samples}\n"
        print(data_str)

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu') ## RTX 4060 Ti 16GB

        print(f"Select device {self.device}")
        self.model = self.model.to(self.device)

        if not os.path.isdir(f"{self.base_results}pretrained_ckpt/"):
            os.mkdir(f"{self.base_results}pretrained_ckpt/")

        self.checkpoint_path = f"{self.base_results}pretrained_ckpt/checkpoint.pth"

    def setHyperParam(self, lr, batch_size, epochs, alfa_loss, alfa_class):

        """ Hyperparameters """
        self.lr = lr
        self.batch_size = batch_size
        self.num_epochs = epochs
        self.alfa_loss = alfa_loss
        self.alfa_class = alfa_class

        summary(self.model, (self.batch_size, 3, 256, 256), device=self.device, depth=4)

    def train(self, loader: DataLoader, optimizer: torch.optim.Adam, 
              loss_fn: nn.Module, device: torch.device):
        
        epoch_loss = 0.0

        self.model.train()

        print(f"Treinando com {len(loader)} mini-batchs")

        for x, y in tqdm(loader):

            x = x.to(device)
            y = y.to(device)

            optimizer.zero_grad()

            y_pred = self.model(x)

            y_disc_pred, y_cup_pred = y_pred[0], y_pred[1]

            disc_loss = loss_fn(y_disc_pred, y[:,:,:,0])
            cup_loss = loss_fn(y_cup_pred, y[:,:,:,1])

            loss = self.alfa_class * disc_loss + (1-self.alfa_class) * cup_loss

            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

        epoch_loss = epoch_loss/len(loader)
            
        return epoch_loss
    
    def evaluate(self, loader: DataLoader, 
                 loss_fn: nn.Module, 
                 device: torch.device):
        epoch_loss = 0.0

        self.model.eval()

        print(f"Validação com {len(loader)} mini-batchs")

        with torch.no_grad():
            for x, y in tqdm(loader):

                x = x.to(device)
                y = y.to(device)

                y_pred = self.model(x)

                y_disc_pred, y_cup_pred = y_pred[0], y_pred[1]

                disc_loss = loss_fn(y_disc_pred, y[:,:,:,0])
                cup_loss = loss_fn(y_cup_pred, y[:,:,:,1])

                loss = disc_loss + cup_loss

                epoch_loss += loss.item()

        epoch_loss = epoch_loss/len(loader)
                
        return epoch_loss

    def run(self):

        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)

        loss_fn= DiceBCELossSigmoid(alfa=self.alfa_loss)

        train_loader = DataLoader(
            dataset=self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=8
        )

        valid_loader = DataLoader(
            dataset=self.valid_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=8
        )

        """ Training the model """
        best_valid_loss = float("inf")

        loss_values = []
        valid_loss_values = []
        epocas = range(self.num_epochs)

        print("Iniciando Treinamento...")
        for epoch in epocas:
            start_time = time.time()
            print(f"Iniciando época {epoch+1} de {self.num_epochs}...")
            train_loss = self.train(train_loader, optimizer, loss_fn, self.device)
            valid_loss = self.evaluate(valid_loader, loss_fn, self.device)

            loss_values.append(train_loss)
            valid_loss_values.append(valid_loss)

            """ Saving the model """
            if valid_loss < best_valid_loss:
                data_str = f"Valid loss improved from {best_valid_loss:2.4f} to {valid_loss:2.4f}. Saving checkpoint: {self.checkpoint_path}"
                print(data_str)

                best_valid_loss = valid_loss
                torch.save(self.model.state_dict(), self.checkpoint_path)

            end_time = time.time()
            epoch_mins, epoch_secs = epoch_time(start_time, end_time)

            data_str = f'Epoch: {epoch+1:02} | Epoch Time: {epoch_mins}m {epoch_secs}s\n'
            data_str += f'\tTrain Loss: {train_loss:2.4f}\n'
            data_str += f'\t Val. Loss: {valid_loss:2.4f}\n'
            print(data_str)

        figura = plt.figure()
        figura.add_subplot(111)
        plt.plot(epocas, loss_values, color='r', label='train loss')
        plt.plot(epocas, valid_loss_values, color='b', label='valid loss')
        plt.title('Loss Comparison Segmentation and Classification')
        plt.ylabel('Loss')
        plt.xlabel('Epocas')
        plt.legend()

        if not os.path.isdir(f"{self.base_results}lossGraf/"):
            os.mkdir(f"{self.base_results}lossGraf/")

        plt.savefig(f'{self.base_results}lossGraf/grafico_{self.trial_number}.png', dpi=200)

        
if __name__ == '__main__':

    if os.name == 'posix':
        base = "/backup/thiago.freire/Dataset/"
        base_results = "/backup/thiago.freire/results/cascade/"
    else:
        base = "C:\\Projetos\\Datasets\\thiago.freire\\"
        base_results = "E:\\results\\double_back_decoder\\"
        
    refuge = f"{base}REFUGE/other"
    origa = f"{base}ORIGA/"

    origa_paths, refuge_paths = loadData(Origa_path=origa, Refuge_path=refuge)

    train, test = train_test_split(origa_paths, test_size=0.2)

    batch_size = 5
    epochs = 3
    lr = 1e-3
    # base_results = "C:\\Projetos\\Timm_Testes\\"

    trainer = Trainer(train, test, base_results=base_results)
    trainer.setHyperParam(lr=lr, batch_size=batch_size, epochs=epochs, alfa_loss = 0.61, alfa_class=0.4)
    trainer.run()