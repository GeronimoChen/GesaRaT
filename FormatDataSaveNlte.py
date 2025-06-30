import os
import sys
import time
import glob
import astropy
import numpy as np

cacheDir=sys.argv[1]
trainTestDir=sys.argv[2]

freqGrid=10**np.linspace(np.log10(5e13),np.log10(5e15),num=2305)
freqWide=freqGrid*(100**(1/2305)-1)

with open('trainList.txt') as reader:
    trainList=reader.read().split('\n')[:-1]
with open('valiList.txt') as reader:
    valiList=reader.read().split('\n')[:-1]
with open('testList.txt') as reader:
    testList=reader.read().split('\n')[:-1]

elemXTrain=[]
densXTrain=[]
JnuXTrain=[]
engXTrain=[]
jnuYTrain=[]
jhiYTrain=[]
jloYTrain=[]
knuYTrain=[]
khiYTrain=[]
kloYTrain=[]
eopYTrain=[]
for i in trainList:
    elemOne=np.load(cacheDir+i+'_elemX.npy')
    print(elemOne.sum(axis=1).min())
    densOne=np.sum(elemOne,axis=1).reshape([-1,1])
    elemOne=elemOne/densOne
    elemOne[elemOne<1e-6]=1e-6
    
    JnuXOne=np.load(cacheDir+i+'_JnuX.npy')
    engXOne=np.sum(JnuXOne*freqWide,axis=1).reshape([-1,1])
    JnuXOne=JnuXOne/JnuXOne.max(axis=1).reshape([-1,1])
    print(JnuXOne.max(axis=1).reshape([-1,1]).max())
    
    jnuYOne=np.load(cacheDir+i+'_jnuY.npy')
    jnuYOne[jnuYOne<1e-22]=1e-22
    jnuYOne=np.log10(jnuYOne)
    jhiYOne=np.max(jnuYOne,axis=1).reshape([-1,1])
    jloYOne=np.min(jnuYOne,axis=1).reshape([-1,1])
    jnuYOne=(jnuYOne-jloYOne)/(jhiYOne-jloYOne)
    
    knuYOne=np.log10(np.load(cacheDir+i+'_knuY.npy'))
    khiYOne=np.max(knuYOne,axis=1).reshape([-1,1])
    kloYOne=np.min(knuYOne,axis=1).reshape([-1,1])
    knuYOne=(knuYOne-kloYOne)/(khiYOne-kloYOne)
    
    eopYOne=np.log10(np.load(cacheDir+i+'_eopY.npy')).reshape([-1,1])
    
    elemXTrain.append(elemOne)
    densXTrain.append(densOne)
    JnuXTrain.append(JnuXOne)
    engXTrain.append(engXOne)
    jnuYTrain.append(jnuYOne)
    jhiYTrain.append(jhiYOne)
    jloYTrain.append(jloYOne)
    knuYTrain.append(knuYOne)
    khiYTrain.append(khiYOne)
    kloYTrain.append(kloYOne)
    eopYTrain.append(eopYOne)
    
elemXTrain=np.concatenate(elemXTrain)
densXTrain=np.concatenate(densXTrain)
JnuXTrain=np.concatenate(JnuXTrain)
engXTrain=np.concatenate(engXTrain)
jnuYTrain=np.concatenate(jnuYTrain)
jhiYTrain=np.concatenate(jhiYTrain)
jloYTrain=np.concatenate(jloYTrain)
knuYTrain=np.concatenate(knuYTrain)
khiYTrain=np.concatenate(khiYTrain)
kloYTrain=np.concatenate(kloYTrain)
eopYTrain=np.concatenate(eopYTrain)

mask=(np.isnan(JnuXTrain.max(axis=1))==False)
elemXTrain=elemXTrain[mask]
densXTrain=densXTrain[mask]
JnuXTrain=JnuXTrain[mask]
engXTrain=engXTrain[mask]
jnuYTrain=jnuYTrain[mask]
jhiYTrain=jhiYTrain[mask]
jloYTrain=jloYTrain[mask]
knuYTrain=knuYTrain[mask]
khiYTrain=khiYTrain[mask]
kloYTrain=kloYTrain[mask]
eopYTrain=eopYTrain[mask]

densXTrain=(np.log10(densXTrain)+23)/4
elemXTrain=(np.log10(elemXTrain)+3)/3
engXTrain=(np.log10(engXTrain)-10.5)/3.5
jhiYTrain=(jhiYTrain+13.5)/1.5
jloYTrain=(jloYTrain+19)/3
khiYTrain=(khiYTrain-2.5)/2.5
kloYTrain=(kloYTrain+3)/3
eopYTrain=(eopYTrain+3)/3

elemXVali=[]
densXVali=[]
JnuXVali=[]
engXVali=[]
jnuYVali=[]
jhiYVali=[]
jloYVali=[]
knuYVali=[]
khiYVali=[]
kloYVali=[]
eopYVali=[]
for i in valiList:
    elemOne=np.load(cacheDir+i+'_elemX.npy')
    print(elemOne.sum(axis=1).min())
    densOne=np.sum(elemOne,axis=1).reshape([-1,1])
    elemOne=elemOne/densOne
    elemOne[elemOne<1e-6]=1e-6
    
    JnuXOne=np.load(cacheDir+i+'_JnuX.npy')
    engXOne=np.sum(JnuXOne*freqWide,axis=1).reshape([-1,1])
    JnuXOne=JnuXOne/JnuXOne.max(axis=1).reshape([-1,1])
    print(JnuXOne.max(axis=1).reshape([-1,1]).max())
    
    jnuYOne=np.load(cacheDir+i+'_jnuY.npy')
    jnuYOne[jnuYOne<1e-22]=1e-22
    jnuYOne=np.log10(jnuYOne)
    jhiYOne=np.max(jnuYOne,axis=1).reshape([-1,1])
    jloYOne=np.min(jnuYOne,axis=1).reshape([-1,1])
    jnuYOne=(jnuYOne-jloYOne)/(jhiYOne-jloYOne)
    
    knuYOne=np.log10(np.load(cacheDir+i+'_knuY.npy'))
    khiYOne=np.max(knuYOne,axis=1).reshape([-1,1])
    kloYOne=np.min(knuYOne,axis=1).reshape([-1,1])
    knuYOne=(knuYOne-kloYOne)/(khiYOne-kloYOne)
    
    eopYOne=np.log10(np.load(cacheDir+i+'_eopY.npy')).reshape([-1,1])
    
    elemXVali.append(elemOne)
    densXVali.append(densOne)
    JnuXVali.append(JnuXOne)
    engXVali.append(engXOne)
    jnuYVali.append(jnuYOne)
    jhiYVali.append(jhiYOne)
    jloYVali.append(jloYOne)
    knuYVali.append(knuYOne)
    khiYVali.append(khiYOne)
    kloYVali.append(kloYOne)
    eopYVali.append(eopYOne)
    
elemXVali=np.concatenate(elemXVali)
densXVali=np.concatenate(densXVali)
JnuXVali=np.concatenate(JnuXVali)
engXVali=np.concatenate(engXVali)
jnuYVali=np.concatenate(jnuYVali)
jhiYVali=np.concatenate(jhiYVali)
jloYVali=np.concatenate(jloYVali)
knuYVali=np.concatenate(knuYVali)
khiYVali=np.concatenate(khiYVali)
kloYVali=np.concatenate(kloYVali)
eopYVali=np.concatenate(eopYVali)

mask=(np.isnan(JnuXVali.max(axis=1))==False)
elemXVali=elemXVali[mask]
densXVali=densXVali[mask]
JnuXVali=JnuXVali[mask]
engXVali=engXVali[mask]
jnuYVali=jnuYVali[mask]
jhiYVali=jhiYVali[mask]
jloYVali=jloYVali[mask]
knuYVali=knuYVali[mask]
khiYVali=khiYVali[mask]
kloYVali=kloYVali[mask]
eopYVali=eopYVali[mask]

densXVali=(np.log10(densXVali)+23)/4
elemXVali=(np.log10(elemXVali)+3)/3
engXVali=(np.log10(engXVali)-10.5)/3.5
jhiYVali=(jhiYVali+13.5)/1.5
jloYVali=(jloYVali+19)/3
khiYVali=(khiYVali-2.5)/2.5
kloYVali=(kloYVali+3)/3
eopYVali=(eopYVali+3)/3

elemXTest=[]
densXTest=[]
JnuXTest=[]
engXTest=[]
jnuYTest=[]
jhiYTest=[]
jloYTest=[]
knuYTest=[]
khiYTest=[]
kloYTest=[]
eopYTest=[]
for i in testList:
    elemOne=np.load(cacheDir+i+'_elemX.npy')
    print(elemOne.sum(axis=1).min())
    densOne=np.sum(elemOne,axis=1).reshape([-1,1])
    elemOne=elemOne/densOne
    elemOne[elemOne<1e-6]=1e-6
    
    JnuXOne=np.load(cacheDir+i+'_JnuX.npy')
    engXOne=np.sum(JnuXOne*freqWide,axis=1).reshape([-1,1])
    JnuXOne=JnuXOne/JnuXOne.max(axis=1).reshape([-1,1])
    print(JnuXOne.max(axis=1).reshape([-1,1]).max())
    
    jnuYOne=np.load(cacheDir+i+'_jnuY.npy')
    jnuYOne[jnuYOne<1e-22]=1e-22
    jnuYOne=np.log10(jnuYOne)
    jhiYOne=np.max(jnuYOne,axis=1).reshape([-1,1])
    jloYOne=np.min(jnuYOne,axis=1).reshape([-1,1])
    jnuYOne=(jnuYOne-jloYOne)/(jhiYOne-jloYOne)
    
    knuYOne=np.log10(np.load(cacheDir+i+'_knuY.npy'))
    khiYOne=np.max(knuYOne,axis=1).reshape([-1,1])
    kloYOne=np.min(knuYOne,axis=1).reshape([-1,1])
    knuYOne=(knuYOne-kloYOne)/(khiYOne-kloYOne)
    
    eopYOne=np.log10(np.load(cacheDir+i+'_eopY.npy')).reshape([-1,1])
    
    elemXTest.append(elemOne)
    densXTest.append(densOne)
    JnuXTest.append(JnuXOne)
    engXTest.append(engXOne)
    jnuYTest.append(jnuYOne)
    jhiYTest.append(jhiYOne)
    jloYTest.append(jloYOne)
    knuYTest.append(knuYOne)
    khiYTest.append(khiYOne)
    kloYTest.append(kloYOne)
    eopYTest.append(eopYOne)
    
elemXTest=np.concatenate(elemXTest)
densXTest=np.concatenate(densXTest)
JnuXTest=np.concatenate(JnuXTest)
engXTest=np.concatenate(engXTest)
jnuYTest=np.concatenate(jnuYTest)
jhiYTest=np.concatenate(jhiYTest)
jloYTest=np.concatenate(jloYTest)
knuYTest=np.concatenate(knuYTest)
khiYTest=np.concatenate(khiYTest)
kloYTest=np.concatenate(kloYTest)
eopYTest=np.concatenate(eopYTest)

mask=(np.isnan(JnuXTest.max(axis=1))==False)
elemXTest=elemXTest[mask]
densXTest=densXTest[mask]
JnuXTest=JnuXTest[mask]
engXTest=engXTest[mask]
jnuYTest=jnuYTest[mask]
jhiYTest=jhiYTest[mask]
jloYTest=jloYTest[mask]
knuYTest=knuYTest[mask]
khiYTest=khiYTest[mask]
kloYTest=kloYTest[mask]
eopYTest=eopYTest[mask]

densXTest=(np.log10(densXTest)+23)/4
elemXTest=(np.log10(elemXTest)+3)/3
engXTest=(np.log10(engXTest)-10.5)/3.5
jhiYTest=(jhiYTest+13.5)/1.5
jloYTest=(jloYTest+19)/3
khiYTest=(khiYTest-2.5)/2.5
kloYTest=(kloYTest+3)/3
eopYTest=(eopYTest+3)/3

np.save(trainTestDir+'elemXTrain.npy',elemXTrain)
np.save(trainTestDir+'densXTrain.npy',densXTrain)
np.save(trainTestDir+'JnuXTrain.npy',JnuXTrain)
np.save(trainTestDir+'engXTrain.npy',engXTrain)
np.save(trainTestDir+'jnuYTrain.npy',jnuYTrain)
np.save(trainTestDir+'jhiYTrain.npy',jhiYTrain)
np.save(trainTestDir+'jloYTrain.npy',jloYTrain)
np.save(trainTestDir+'knuYTrain.npy',knuYTrain)
np.save(trainTestDir+'khiYTrain.npy',khiYTrain)
np.save(trainTestDir+'kloYTrain.npy',kloYTrain)
np.save(trainTestDir+'eopYTrain.npy',eopYTrain)

np.save(trainTestDir+'elemXVali.npy',elemXVali)
np.save(trainTestDir+'densXVali.npy',densXVali)
np.save(trainTestDir+'JnuXVali.npy',JnuXVali)
np.save(trainTestDir+'engXVali.npy',engXVali)
np.save(trainTestDir+'jnuYVali.npy',jnuYVali)
np.save(trainTestDir+'jhiYVali.npy',jhiYVali)
np.save(trainTestDir+'jloYVali.npy',jloYVali)
np.save(trainTestDir+'knuYVali.npy',knuYVali)
np.save(trainTestDir+'khiYVali.npy',khiYVali)
np.save(trainTestDir+'kloYVali.npy',kloYVali)
np.save(trainTestDir+'eopYVali.npy',eopYVali)

np.save(trainTestDir+'elemXTest.npy',elemXTest)
np.save(trainTestDir+'densXTest.npy',densXTest)
np.save(trainTestDir+'JnuXTest.npy',JnuXTest)
np.save(trainTestDir+'engXTest.npy',engXTest)
np.save(trainTestDir+'jnuYTest.npy',jnuYTest)
np.save(trainTestDir+'jhiYTest.npy',jhiYTest)
np.save(trainTestDir+'jloYTest.npy',jloYTest)
np.save(trainTestDir+'knuYTest.npy',knuYTest)
np.save(trainTestDir+'khiYTest.npy',khiYTest)
np.save(trainTestDir+'kloYTest.npy',kloYTest)
np.save(trainTestDir+'eopYTest.npy',eopYTest)














