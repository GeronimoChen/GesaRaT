import os
import sys
import time
import tqdm
import glob
import yaml
import h5py
import numpy as np
import astropy.constants as c
import radioactivedecay as radk
from scipy.interpolate import interp1d
sigmaT=c.sigma_T.to('cm^2').value

modelOne=sys.argv[1]
sedonaRunDir=sys.argv[2]
cacheDir=sys.argv[3]

defaIsoNames=[]
for nucName in radk.DEFAULTDATA.nuclides:
    defaIsoNames.append(nucName.replace('-','').lower())
defaIsoNames=np.array(defaIsoNames)
defaIsoSedName=[]
for nucName in defaIsoNames:
    nuclideOne=radk.Nuclide(nucName)
    defaIsoSedName.append(str(nuclideOne.Z)+'.'+str(nuclideOne.A))
defaIsoSedName=np.array(defaIsoSedName)

elemOne=np.loadtxt(sedonaRunDir+modelOne+'/'+modelOne+'_sedona.mod',skiprows=3)
with open(sedonaRunDir+modelOne+'/'+modelOne+'_sedona.mod','r') as reader:
    sedElemNameList=reader.read().split('\n')[2].split(' ')[:-1]
plasList=glob.glob(sedonaRunDir+modelOne+'/'+'plt_*.h5')

elemX=[]
JnuX=[]
jnuY=[]
knuY=[]
eopY=[]
for plasOne in plasList:
    if plasOne.split('/')[-1]=='plt_00000.h5':continue
    if plasOne.split('/')[-1]=='plt_00001.h5':continue
    plasMin=sedonaRunDir+modelOne+'/plt_'+str(int(plasOne.split('/')[-1].split('_')[-1].split('.h5')[0])+100000-1)[1:]+'.h5'
    with h5py.File(plasOne) as h5File:
        expTime=np.array(h5File['time'])[0]
        for zInd in range(len(elemOne)):
            #JnuX.append(np.array(h5File['zonedata'][str(zInd)]['Jnu']))
            jnuY.append(np.array(h5File['zonedata'][str(zInd)]['emissivity']))
            knuY.append(np.array(h5File['zonedata'][str(zInd)]['opacity']))
            print(zInd)
            isotEvo={}
            for isotInd in range(len(sedElemNameList)):
                isotEvo[defaIsoNames[np.where(defaIsoSedName==sedElemNameList[isotInd])[0][0]]]=elemOne[zInd,isotInd+4]*elemOne[zInd,1]
            isotEvo=radk.Inventory(isotEvo,'g')
            isotEvoEnd=isotEvo.decay(expTime-86400,'s')
            elemEvoOne=np.zeros(28)
            for isotInd in range(len(sedElemNameList)):
                defaInd=np.where(defaIsoSedName==sedElemNameList[isotInd])[0][0]
                elemInd=int(sedElemNameList[isotInd].split('.')[0])-1
                if elemInd>=28:continue
                elemEvoOne[elemInd]+=isotEvoEnd.mass_fractions()[radk.DEFAULTDATA.nuclides[defaInd]]
            elemEvoOne=elemEvoOne*elemOne[zInd,2]*(86400/expTime)**3
            elemX.append(elemEvoOne)
            eopYOne=np.array(h5File['n_elec'])[zInd]*sigmaT/np.array(h5File['rho'])[zInd]
            eopY.append(eopYOne)
    with h5py.File(plasMin) as h5File:
        for zInd in range(len(elemOne)):
            JnuX.append(np.array(h5File['zonedata'][str(zInd)]['Jnu']))
elemX=np.array(elemX)
JnuX=np.array(JnuX)
jnuY=np.array(jnuY)
knuY=np.array(knuY)
eopY=np.array(eopY)
np.save(cacheDir+modelOne+'_elemX.npy',elemX)
np.save(cacheDir+modelOne+'_JnuX.npy',JnuX)
np.save(cacheDir+modelOne+'_jnuY.npy',jnuY)
np.save(cacheDir+modelOne+'_knuY.npy',knuY)
np.save(cacheDir+modelOne+'_eopY.npy',eopY)

