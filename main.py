import os
from train_loss import Trainer
from utils import loadData
from test_loss import Tester
from sklearn.model_selection import train_test_split
import numpy as np
import optuna
# Press Shift+F10 to execute it or replace it with your code.
# Press Double Shift to search everywhere for classes, files, tool windows, actions, and settings.

os.environ['CUDA_LAUNCH_BLOCKING']="1"
os.environ['TORCH_USE_CUDA_DSA'] = "1"

def model(batch_size, lr, epochs, alfa_loss=0.5, alfa_class=0.5, trial_number=1):  

    base = ""
    base_results = ""
    if os.name == 'posix':
        base = "/backup/thiago.freire/Dataset/"
        base_results = "/backup/thiago.freire/results/teste/"
    else:
        base = "C:/Projetos/Datasets/thiago.freire/"
        base_results = "E:\\results\\teste\\"
        
    refuge = f"{base}REFUGE/other"
    origa = f"{base}ORIGA/"

    origa_paths, refuge_paths = loadData(Refuge_path=refuge, Origa_path=origa)


    train = np.concatenate([origa_paths, refuge_paths], axis=0)
    train, validation = train_test_split(train, test_size=0.15)
    train, test = train_test_split(train, test_size=0.15)

    print(f"Treino: {len(train)}\tValidação: {len(validation)}\tTeste: {len(test)}" )

    trainer = Trainer(train, validation, base_results=base_results, trial_number=trial_number)
    trainer.setHyperParam(lr=lr, batch_size=batch_size, epochs=epochs, 
                        alfa_loss=alfa_loss, alfa_class=alfa_class)
    trainer.run()

    tester = Tester(test, base_results)
    return tester.run()

def objective(trial: optuna.Trial):

    batch_size = trial.suggest_int(name="batch_size", low=35, high=65, step=5)
    lr = trial.suggest_float(name="learning_rate", low=1e-4, high=1e-2)
    alfa_loss = trial.suggest_float(name="alfa_loss", low=0.3, high=0.7, step=0.05)
    alfa_class = trial.suggest_float(name="alfa_loss", low=0.3, high=0.7, step=0.05)
    epochs = 20

    dice_disc, dice_cup = model(batch_size, lr, epochs, alfa_loss, alfa_class, trial.number)
    
    return dice_cup, dice_disc

def runOptuna():


    study = optuna.create_study(
        storage="postgresql://postgres:postgres@192.168.200.169/optuna_testes",  # Specify the storage URL here.
        study_name="Optimização do Modelo",
        load_if_exists=True,  # permite retomar o estudo
        directions=["maximize", "maximize"])

    study.optimize(objective, n_trials=12)

# Press the green button in the gutter to run the script.
if __name__ == '__main__':

    runOptuna()
    # model(k = 2, batch_size = 13, epochs = 50,  
    #       n_folds = 1, albu_scale = 2, 
    #       alfa_loss = 0.61)
            
    # iou_disc, iou_cup, dice_disc, dice_cup = model(n_folds=1)
    