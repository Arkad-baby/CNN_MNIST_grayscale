import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from torchvision import datasets,transforms
from torch.utils.data import DataLoader

#Parameters
channel_Grayscale=1
nFilters=8      #K
pixelSpacing=1   #S
WidthFilter=5    #F
padding_size=2   #P

learning_rate=1e-3
device='cuda' if torch.cuda.is_available() else 'cpu'
batch_size=64
#pipeline
transform=transforms.Compose([
    transforms.ToTensor(),  #converts[0,255] -> [0,1]
    transforms.Normalize(mean=(0.5,), std=(0.5,))  #[out=(x-mean)/std]
    #converts[0-1]->[-1,+1]
])
train_data=datasets.MNIST(root='data',train=True,download=True,transform=transform)
test_data=datasets.MNIST(root="data",train=False,transform=transform)

train_Loader=DataLoader(train_data,batch_size=batch_size,shuffle=True)
test_Loader=DataLoader(test_data,batch_size=batch_size,shuffle=False)
#images (64,1,28,28) ,labels([64])

loss_iter=200
@torch.no_grad()
def estimate_loss():
    loss_out={"train":0,"test":0}
    for split in ["train",'test']:
        data=train_Loader if split=='train' else test_Loader
        data_iter=iter(data)
        losses=torch.zeros(loss_iter,device=device)
        for i in range(loss_iter):
            try:
                images, labels = next(data_iter)
            except StopIteration:
                data_iter = iter(data)
                images, labels = next(data_iter)
                
            images, labels = images.to(device), labels.to(device)
            logits=model(images)
            loss=criterion(logits,labels)
            losses[i]=loss
        loss_out[split]=losses.mean().item()
    return loss_out
            
#Define CNN model
class DigitalCNNModel(nn.Module):
    def __init__(self,):
        super().__init__()
        self.conv1=nn.Conv2d(
            in_channels=channel_Grayscale,out_channels=nFilters,stride=pixelSpacing,kernel_size=WidthFilter,padding=padding_size)  #((batch_size,nFilters,))
        
        self.conv2=nn.Conv2d(in_channels=nFilters,out_channels=nFilters,stride=pixelSpacing,kernel_size=WidthFilter,padding=padding_size)
        
        self.max_pool=nn.MaxPool2d(kernel_size=2,stride=2)

        self.fc1=nn.Linear(nFilters*7*7,128)
        self.fc2=nn.Linear(128,10) 
        
    def forward(self,x):
        x= F.relu(self.conv1(x))
        x=self.max_pool(x)
        x= F.relu(self.conv2(x))
        x=self.max_pool(x)
        B,C,H,W=x.shape
        x=x.view(B,C*H*W)
        x=F.relu(self.fc1(x))
        x=self.fc2(x)
        return x   #[batch_size, num_classes]
    
#train the model
model=DigitalCNNModel()
model=model.to(device=device)

criterion = nn.CrossEntropyLoss()
optimizer=torch.optim.AdamW(params=model.parameters(),lr=learning_rate)

images,labels=next(iter(train_Loader))
images,labels=images.to(device=device), labels.to(device=device)
logits=model(images)
print(logits.shape)

loss_out=estimate_loss()
print(loss_out)

epochs=5
for epoch in range(epochs):
    loss_out=estimate_loss()
    print(loss_out)
       
    for images,labels in train_Loader:
        images,labels=images.to(device=device),labels.to(device=device)

        optimizer.zero_grad(set_to_none=True)
        logits=model(images)
        loss=criterion(logits,labels)
        loss.backward()
        optimizer.step()
        
import numpy as np

images,labels=next(iter(train_Loader))
images,labels=images.to(device=device), labels.to(device=device)
logits=model(images)
values,indices=torch.max(logits,1)  #returns value and the index

fig=plt.figure(figsize=(10,8))
for i in range(40):
    #divide the fig in 2 rows and 5 columns and pick the (i+1)th position
    ax=fig.add_subplot(4,10,i+1,xticks=[],yticks=[])
    img=images[i].cpu().numpy().squeeze()
    ax.imshow(img,cmap='gray')
    ax.set_title(f"{indices[i].item()}")

plt.show()


