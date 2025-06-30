import os
import sys
import time
import tqdm
import glob
import yaml
import h5py
import astropy
import torch as t
import numpy as np
import pandas as pd
from torch import nn
from scipy.interpolate import interp1d
from scipy.ndimage.filters import gaussian_filter1d
from sklearn.model_selection import train_test_split
cli=c.c.to('cm/s').value
plt.style.use('default')

batchSize=int(sys.argv[1])#128
lRate=float(sys.argv[2])#0.001
hiloAdj=float(sys.argv[3])#1000
saveDir=sys.argv[4]#'Test/'
trainTestDir=sys.argv[5]

elemXTrain=np.load('elemXTrain.npy')
trainAllSize=len(elemXTrain)
shuffler=np.random.choice(np.arange(len(elemXTrain)),size=len(elemXTrain),replace=False)
elemXTrain=t.tensor(np.load(trainTestDir+'elemXTrain.npy')[shuffler]).split(batchSize)
densXTrain=t.tensor(np.load(trainTestDir+'densXTrain.npy')[shuffler]).split(batchSize)
JnuXTrain=t.tensor(np.expand_dims(np.load(trainTestDir+'JnuXTrain.npy'),1)[shuffler]).split(batchSize)
engXTrain=t.tensor(np.load(trainTestDir+'engXTrain.npy')[shuffler]).split(batchSize)
jnuYTrain=t.tensor(np.load(trainTestDir+'jnuYTrain.npy')[shuffler]).split(batchSize)
jhiYTrain=t.tensor(np.load(trainTestDir+'jhiYTrain.npy')[shuffler]).split(batchSize)
jloYTrain=t.tensor(np.load(trainTestDir+'jloYTrain.npy')[shuffler]).split(batchSize)
knuYTrain=t.tensor(np.load(trainTestDir+'knuYTrain.npy')[shuffler]).split(batchSize)
khiYTrain=t.tensor(np.load(trainTestDir+'khiYTrain.npy')[shuffler]).split(batchSize)
kloYTrain=t.tensor(np.load(trainTestDir+'kloYTrain.npy')[shuffler]).split(batchSize)
eopYTrain=t.tensor(np.load(trainTestDir+'eopYTrain.npy')[shuffler]).split(batchSize)

elemXVali=np.load('elemXVali.npy')
valiAllSize=len(elemXVali)
shuffler=np.random.choice(np.arange(len(elemXVali)),size=len(elemXVali),replace=False)
elemXVali=t.tensor(np.load(trainTestDir+'elemXVali.npy')[shuffler]).split(batchSize)
densXVali=t.tensor(np.load(trainTestDir+'densXVali.npy')[shuffler]).split(batchSize)
JnuXVali=t.tensor(np.expand_dims(np.load(trainTestDir+'JnuXVali.npy'),1)[shuffler]).split(batchSize)
engXVali=t.tensor(np.load(trainTestDir+'engXVali.npy')[shuffler]).split(batchSize)
jnuYVali=t.tensor(np.load(trainTestDir+'jnuYVali.npy')[shuffler]).split(batchSize)
jhiYVali=t.tensor(np.load(trainTestDir+'jhiYVali.npy')[shuffler]).split(batchSize)
jloYVali=t.tensor(np.load(trainTestDir+'jloYVali.npy')[shuffler]).split(batchSize)
knuYVali=t.tensor(np.load(trainTestDir+'knuYVali.npy')[shuffler]).split(batchSize)
khiYVali=t.tensor(np.load(trainTestDir+'khiYVali.npy')[shuffler]).split(batchSize)
kloYVali=t.tensor(np.load(trainTestDir+'kloYVali.npy')[shuffler]).split(batchSize)
eopYVali=t.tensor(np.load(trainTestDir+'eopYVali.npy')[shuffler]).split(batchSize)

elemXTest=np.load('elemXTest.npy')
testAllSize=len(elemXTest)
shuffler=np.random.choice(np.arange(len(elemXTest)),size=len(elemXTest),replace=False)
elemXTest=t.tensor(np.load(trainTestDir+'elemXTest.npy')[shuffler]).split(batchSize)
densXTest=t.tensor(np.load(trainTestDir+'densXTest.npy')[shuffler]).split(batchSize)
JnuXTest=t.tensor(np.expand_dims(np.load(trainTestDir+'JnuXTest.npy'),1)[shuffler]).split(batchSize)
engXTest=t.tensor(np.load(trainTestDir+'engXTest.npy')[shuffler]).split(batchSize)
jnuYTest=t.tensor(np.load(trainTestDir+'jnuYTest.npy')[shuffler]).split(batchSize)
jhiYTest=t.tensor(np.load(trainTestDir+'jhiYTest.npy')[shuffler]).split(batchSize)
jloYTest=t.tensor(np.load(trainTestDir+'jloYTest.npy')[shuffler]).split(batchSize)
knuYTest=t.tensor(np.load(trainTestDir+'knuYTest.npy')[shuffler]).split(batchSize)
khiYTest=t.tensor(np.load(trainTestDir+'khiYTest.npy')[shuffler]).split(batchSize)
kloYTest=t.tensor(np.load(trainTestDir+'kloYTest.npy')[shuffler]).split(batchSize)
eopYTest=t.tensor(np.load(trainTestDir+'eopYTest.npy')[shuffler]).split(batchSize)

class BasicConv1d(nn.Module):
    def __init__(self,in_channels:int,out_channels:int,out_length:int,kernel_size:int,**kwargs)->None:
        super().__init__()
        self.conv=nn.Conv1d(in_channels,out_channels,kernel_size,bias=False,**kwargs)
        self.bn=nn.LayerNorm((out_channels,out_length))
    def forward(self,x:t.Tensor)->t.Tensor:
        x=self.conv(x)
        x=self.bn(x)
        return t.nn.functional.relu(x,inplace=True)
class AMulti(nn.Module):
    def __init__(self):
        super(AMulti,self).__init__()
        self.Conv1=BasicConv1d(1,32,2305,3,padding='same')
        self.Conv2=BasicConv1d(32,64,2305,5,padding='same')
        self.Conv3=BasicConv1d(64,128,2305,7,padding='same')
        self.Conv4=BasicConv1d(128,128,2305,3,padding='same')
        self.Pool1=nn.MaxPool1d(2)
        self.Conv5=BasicConv1d(128,128,1152,3,padding='same')
        self.Conv6=BasicConv1d(128,128,1152,5,padding='same')
        self.Conv7=BasicConv1d(128,128,1152,7,padding='same')
        self.Conv8=BasicConv1d(128,128,1152,3,padding='same')
        self.Pool2=nn.MaxPool1d(2)
        self.Conv9=BasicConv1d(128,64,576,3,padding='same')
        self.Conv10=BasicConv1d(64,64,576,5,padding='same')
        self.Conv11=BasicConv1d(64,64,576,7,padding='same')
        self.Conv12=BasicConv1d(64,64,576,3,padding='same')
        self.Pool3=nn.MaxPool1d(2)
        self.Conv13=BasicConv1d(64,64,288,3,padding='same')
        self.Conv14=BasicConv1d(64,64,288,5,padding='same')
        self.Conv15=BasicConv1d(64,64,288,7,padding='same')
        self.Conv16=BasicConv1d(64,8,288,3,padding='same')
        self.Pool4=nn.MaxPool1d(2)
        
        self.FC1=nn.Linear(1182,1500)
        self.FC2=nn.Linear(1500,1500)
        self.FC3=nn.Linear(1500,1160)
        
        self.CFC1=nn.Linear(1160,700)
        self.CFC2=nn.Linear(700,200)
        
        self.CFO1=nn.Linear(200,1)
        self.CFO2=nn.Linear(200,1)
        self.CFO3=nn.Linear(200,1)
        self.CFO4=nn.Linear(200,1)
        self.CFO5=nn.Linear(200,1)
        
        self.UpSa1=nn.Upsample(scale_factor=2)
        self.UConv1=BasicConv1d(8,32,290,3,padding='same')
        self.UConv2=BasicConv1d(32,64,290,5,padding='same')
        self.UConv3=BasicConv1d(64,128,290,7,padding='same')
        self.UConv4=BasicConv1d(128,128,290,3,padding='same')
        self.UpSa2=nn.Upsample(scale_factor=2)
        self.UConv5=BasicConv1d(128,128,578,3,padding='valid')
        self.UConv6=BasicConv1d(128,128,578,5,padding='same')
        self.UConv7=BasicConv1d(128,128,578,7,padding='same')
        self.UConv8=BasicConv1d(128,128,578,3,padding='same')
        self.UpSa3=nn.Upsample(scale_factor=2)
        self.UConv9=BasicConv1d(128,64,1154,3,padding='valid')
        self.UConv10=BasicConv1d(64,64,1154,5,padding='same')
        self.UConv11=BasicConv1d(64,64,1154,7,padding='same')
        self.UConv12=BasicConv1d(64,64,1154,3,padding='same')
        self.UpSa4=nn.Upsample(scale_factor=2)
        self.UConv13=BasicConv1d(64,64,2306,3,padding='valid')
        self.UConv14=BasicConv1d(64,64,2306,5,padding='same')
        self.UConv15=BasicConv1d(64,64,2306,7,padding='same')
        self.UConv16=BasicConv1d(64,32,2306,3,padding='same')
        
        self.UConv17=nn.Conv1d(32,1,2,padding='valid')
        self.UConv18=nn.Conv1d(32,1,2,padding='valid')
        
    def forward(self,elemX,densX,JnuX,engX):
        x=self.Conv1(JnuX)
        x=self.Conv2(x)
        x=self.Conv3(x)
        x=self.Conv4(x)
        x=self.Pool1(x)
        
        x=self.Conv5(x)
        x=self.Conv6(x)
        x=self.Conv7(x)
        x=self.Conv8(x)
        x=self.Pool2(x)
        
        x=self.Conv9(x)
        x=self.Conv10(x)
        x=self.Conv11(x)
        x=self.Conv12(x)
        x=self.Pool3(x)
        
        x=self.Conv13(x)
        x=self.Conv14(x)
        x=self.Conv15(x)
        x=self.Conv16(x)
        x=self.Pool4(x)
        
        x=x.reshape(x.shape[0],-1)
        x=t.cat([x,elemX,densX,engX],1)
        x=nn.ReLU()(self.FC1(x))
        x=nn.ReLU()(self.FC2(x))
        x=nn.ReLU()(self.FC3(x))
        
        xc=nn.ReLU()(self.CFC1(x))
        xc=nn.ReLU()(self.CFC2(xc))
        
        jhiY=self.CFO1(xc)
        jloY=self.CFO2(xc)
        khiY=self.CFO3(xc)
        kloY=self.CFO4(xc)
        eopY=self.CFO5(xc)
        
        x=x.reshape(x.shape[0],8,145)
        x=self.UConv4(self.UConv3(self.UConv2(self.UConv1(self.UpSa1(x)))))
        x=self.UConv8(self.UConv7(self.UConv6(self.UConv5(self.UpSa2(x)))))
        x=self.UConv12(self.UConv11(self.UConv10(self.UConv9(self.UpSa3(x)))))
        x=self.UConv16(self.UConv15(self.UConv14(self.UConv13(self.UpSa4(x)))))
        
        jnuY=self.UConv17(x).reshape(x.shape[0],-1)
        knuY=self.UConv18(x).reshape(x.shape[0],-1)
        
        return jnuY,jhiY,jloY,knuY,khiY,kloY,eopY
AMultiNet=AMulti().float().cuda()
optimTor=t.optim.Adam(AMultiNet.parameters(),lr=lRate)

ljnTrainList=[]
ljhTrainList=[]
ljlTrainList=[]
lknTrainList=[]
lkhTrainList=[]
lklTrainList=[]
leoTrainList=[]
lossAdjTrainList=[]

ljnValiList=[]
ljhValiList=[]
ljlValiList=[]
lknValiList=[]
lkhValiList=[]
lklValiList=[]
leoValiList=[]
lossAdjValiList=[]

for epochId in range(200):
    lossAdjOne=0
    for batchId in range(len(JnuXTrain)):
        AMultiNet.zero_grad()
        JnuXIn=JnuXTrain[batchId].float().cuda()
        engXIn=engXTrain[batchId].float().cuda()
        elemXIn=elemXTrain[batchId].float().cuda()
        densXIn=densXTrain[batchId].float().cuda()
        jnuYTrue=jnuYTrain[batchId].float().cuda()
        jhiYTrue=jhiYTrain[batchId].float().cuda()
        jloYTrue=jloYTrain[batchId].float().cuda()
        knuYTrue=knuYTrain[batchId].float().cuda()
        khiYTrue=khiYTrain[batchId].float().cuda()
        kloYTrue=kloYTrain[batchId].float().cuda()
        eopYTrue=eopYTrain[batchId].float().cuda()
        jnuYOut,jhiYOut,jloYOut,knuYOut,khiYOut,kloYOut,eopYOut=AMultiNet(elemXIn,densXIn,JnuXIn,engXIn)
        lossjnuY=t.sum((jnuYOut-jnuYTrue)**2)
        lossjhiY=t.sum((jhiYOut-jhiYTrue)**2)
        lossjloY=t.sum((jloYOut-jloYTrue)**2)
        lossknuY=t.sum((knuYOut-knuYTrue)**2)
        losskhiY=t.sum((khiYOut-khiYTrue)**2)
        losskloY=t.sum((kloYOut-kloYTrue)**2)
        losseopY=t.sum((eopYOut-eopYTrue)**2)
        
        ljnTrainList.append(lossjnuY.item())
        ljhTrainList.append(lossjhiY.item())
        ljlTrainList.append(lossjloY.item())
        lknTrainList.append(lossknuY.item())
        lkhTrainList.append(losskhiY.item())
        lklTrainList.append(losskloY.item())
        leoTrainList.append(losseopY.item())
        
        loss=(lossjnuY+lossjhiY*hiloAdj+lossjloY*hiloAdj+
              lossknuY+losskhiY*hiloAdj+losskloY*hiloAdj+losseopY*hiloAdj)/len(JnuXIn)/(2305*2+5)
        loss.backward()
        optimTor.step()
        print(epochId,batchId,'adjusted loss',loss.item())
        lossAdjOne=lossAdjOne+loss.item()*len(JnuXIn)
    lossAdjOne=lossAdjOne/trainAllSize
    lossAdjTrainList.append(lossAdjOne)
    
    lossAdjOne=0
    for batchId in range(len(JnuXVali)):
        AMultiNet.zero_grad()
        JnuXIn=JnuXVali[batchId].float().cuda()
        engXIn=engXVali[batchId].float().cuda()
        elemXIn=elemXVali[batchId].float().cuda()
        densXIn=densXVali[batchId].float().cuda()
        jnuYTrue=jnuYVali[batchId].float().cuda()
        jhiYTrue=jhiYVali[batchId].float().cuda()
        jloYTrue=jloYVali[batchId].float().cuda()
        knuYTrue=knuYVali[batchId].float().cuda()
        khiYTrue=khiYVali[batchId].float().cuda()
        kloYTrue=kloYVali[batchId].float().cuda()
        eopYTrue=eopYVali[batchId].float().cuda()
        jnuYOut,jhiYOut,jloYOut,knuYOut,khiYOut,kloYOut,eopYOut=AMultiNet(elemXIn,densXIn,JnuXIn,engXIn)
        lossjnuY=t.sum((jnuYOut-jnuYTrue)**2)
        lossjhiY=t.sum((jhiYOut-jhiYTrue)**2)
        lossjloY=t.sum((jloYOut-jloYTrue)**2)
        lossknuY=t.sum((knuYOut-knuYTrue)**2)
        losskhiY=t.sum((khiYOut-khiYTrue)**2)
        losskloY=t.sum((kloYOut-kloYTrue)**2)
        losseopY=t.sum((eopYOut-eopYTrue)**2)
        
        ljnValiList.append(lossjnuY.item())
        ljhValiList.append(lossjhiY.item())
        ljlValiList.append(lossjloY.item())
        lknValiList.append(lossknuY.item())
        lkhValiList.append(losskhiY.item())
        lklValiList.append(losskloY.item())
        leoValiList.append(losseopY.item())
        
        loss=(lossjnuY+lossjhiY*hiloAdj+lossjloY*hiloAdj+
              lossknuY+losskhiY*hiloAdj+losskloY*hiloAdj+losseopY*hiloAdj)/len(JnuXIn)/(2305*2+5)
        lossAdjOne=lossAdjOne+loss.item()*len(JnuXIn)
    lossAdjOne=lossAdjOne/valiAllSize
    lossAdjValiList.append(lossAdjOne)
    
    np.save(saveDir+'lossjnuYTrain.npy',np.array(ljnTrainList))
    np.save(saveDir+'lossjhiYTrain.npy',np.array(ljhTrainList))
    np.save(saveDir+'lossjloYTrain.npy',np.array(ljlTrainList))
    np.save(saveDir+'lossknuYTrain.npy',np.array(lknTrainList))
    np.save(saveDir+'losskhiYTrain.npy',np.array(lkhTrainList))
    np.save(saveDir+'losskloYTrain.npy',np.array(lklTrainList))
    np.save(saveDir+'losseopYTrain.npy',np.array(leoTrainList))
    np.save(saveDir+'lossAdjTrainList.npy',np.array(lossAdjTrainList))
    np.save(saveDir+'lossjnuYVali.npy',np.array(ljnValiList))
    np.save(saveDir+'lossjhiYVali.npy',np.array(ljhValiList))
    np.save(saveDir+'lossjloYVali.npy',np.array(ljlValiList))
    np.save(saveDir+'lossknuYVali.npy',np.array(lknValiList))
    np.save(saveDir+'losskhiYVali.npy',np.array(lkhValiList))
    np.save(saveDir+'losskloYVali.npy',np.array(lklValiList))
    np.save(saveDir+'losseopYVali.npy',np.array(leoValiList))
    np.save(saveDir+'lossAdjValiList.npy',np.array(lossAdjValiList))
    t.save(AMultiNet.state_dict(),saveDir+'Model_'+str(epochId)+'.h5')
    
    if (epochId>1) and (lossAdjOne<=np.min(np.array(lossAdjValiList))):
        t.save(AMultiNet.state_dict(),saveDir+'ModelCurrentBest.h5')
    







