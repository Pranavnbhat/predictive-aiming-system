import torch

from torch import nn 
from torch.utils.data import DataLoader
from torch.utils.data import TensorDataset
from torchvision import datasets 
from torchvision.transforms import v2


import numpy as np 

import pandas as pd
from pathlib import Path






#SETTINGS/ BASIC SETUP
if torch.cuda.is_available():   device="cuda"
else:   device="cpu"
print('Using ', device, ' to run the model')

base_dir=Path(__file__).resolve().parent
model_path=base_dir / "model.pth"
data_storage_path=base_dir /"data"/ "data.csv"
#img_path=base_dir/"images"






#MODEL 
class Model(nn.Module):
    
    def __init__(self):
        super().__init__()
        
        self.flatten=nn.Flatten()
        self.stack=nn.Sequential(
            nn.Linear(5,25),
            nn.ReLU(),
            nn.Linear(25,25),
            nn.ReLU(),
            nn.Linear(25,2),
        )
        
    def forward(self,x):
        raw_scores=self.stack(x)
        return raw_scores







#lOADING DATA 
def load_csv():
    
    final_data=[]
    test_data=[]
    data = pd.read_csv("data/data.csv")
    for duck_id, single_duck_data in data.groupby("duck_id"):
        if len(single_duck_data) <= 20:
            continue
        else:   
            final_data.append(single_duck_data.iloc[:-20][["x", "y", "vx", "vy", "time"]])
            test_data.append(single_duck_data[["x", "y",'vx','vy','time']].shift(-20).iloc[:-20])
            
    return np.concatenate(final_data), np.concatenate(test_data)


def load_data(batch_size=None):
    X,y= load_csv()
    X=torch.from_numpy(X).float()
    y = torch.from_numpy(y).float()
    
    training_dataloader = DataLoader(
        TensorDataset(X, y),
        batch_size=batch_size,
        shuffle=False
    )

    return training_dataloader
   

#TRAINING FUNCTION 
def train(model,dataloader,optimizer):
    model.train()    #swithces model to training mode only 
    loss_fn = nn.MSELoss()
    
    batch_size=dataloader.batch_size
    data_size=len(dataloader.dataset)                          #data_size = len(training_data) doesnt work as training_data isnt defined
    
    for current_batch, (current_values,future_values) in enumerate(dataloader):
    
        current_values = current_values.to(device)
        future_values = future_values.to(device)
      
        #FORWARD PASS 
        prediction=model(current_values)
        loss=loss_fn(prediction,future_values)      

        #BACKPASS
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        #report progress
        processed=((current_batch+1)*batch_size)
        if processed%1000==0:
            
            print('\nLoss is ', loss.item())
            print('Images processed =', processed,'/',data_size)             

#TESTING FUNCTION 
def test(model, dataloader):
    model.eval()

    with torch.inference_mode():
        for positions, labels in dataloader:

            positions = positions.to(device)
            labels = labels.to(device)

            prediction = model(positions)




#TRAINING MODE 
def train_model(epochs,lr,batch_size):

    print('Loading data to train model on.............')
    training_dataloader=load_data(batch_size)
    
    
    print('Data loaded successfully.\nTraining a new model...............')
    
    model = Model().to(device)

    previous_accuracy = None
    
    if model_path.exists():
            
        print("==============================")
        print('\nOlder model found') 
        print('Loading older model.........')
        
            
        
        model.load_state_dict(torch.load(model_path, weights_only=True))
        previous_accuracy=test(model,testing_dataloader)
        print('Model loaded successfully.')
        print('Model accuracy is',previous_accuracy*100,'%')
        print("==============================")    
    
    
    optimizer=torch.optim.Adam(
        model.parameters(),
        lr=lr
    )
    for epoch in range(epochs):
        
        print("\n==============================")
        print("EPOCH", epoch+1, "/", epochs)
        print("==============================")
        
        train(model,training_dataloader,optimizer)
        
        
        #accuracy=test(model, testing_dataloader)
        
        
        
    print("\nTraining complete")
    #print('Accuracy is ', accuracy*100,'%')
    

        
    
    if previous_accuracy is not None:
        
        
        if accuracy>previous_accuracy:
            diff=(accuracy-previous_accuracy)*100
            torch.save(model.state_dict(), model_path)
            print(f"Newer model's accuracy is higher by {diff}%, saving newer model to ", model_path)
        else: 
            diff=(previous_accuracy-accuracy)*100
            print(f"Older model's accuracy is higher by {diff}%, not saving the newer model")
    
    else:   torch.save(model.state_dict(), model_path); print("Model saved to ", model_path)



#TESTING MODE
def prediction_mode(position_getter):
    if not model_path.exists():
        print('No model found in', model_path)
        return

    model = Model().to(device)
    model.load_state_dict(torch.load(model_path, weights_only=True))
    model.eval()
    positions=position_getter
    with torch.inference_mode():
        positions = positions.to(device)
        result = model(positions)

    print(result)
    return result






#MAIN MENU AND DEFAULTS 
def main_menu():
    global device
    print("\n==============================")
    print("       DIGIT GUESSER")
    print("==============================")

    print("1. Train model")
    print("2. Test model")
    print("3. Change device")
    print('4. Exit')
    print("==============================")

    choice = input("\nChoose an option (1/2/3/4): ").strip()

    if choice=="1":
        #CHECK PREVIOUS SAVED DATA 
        #ASK(IF NO SAVES) FOR NEW VALUES 
        
        
        
        epoch=int(input('Enter number of epochs '))
        lr=float(input('Enter learning rate '))
        batch_size=int(input('Enter batch size ' ))
        
        train_model(epoch,lr,batch_size)
        main_menu()
        
    elif choice=="2":
        
        pass
        
        main_menu()
        


    elif choice=="3":
        if device=="cuda":
            device="cpu"
            
        elif torch.cuda.is_available(): device="cuda"
        else: print('Switching device unavailable')
        
        print(f"Using {device} device")
        main_menu()
    
    elif choice=="4":
        print('Closing............')
        return
        
        
        

    else: print('Invalid option')
    
    
main_menu()

