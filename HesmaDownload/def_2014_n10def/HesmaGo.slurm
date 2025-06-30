#!/bin/bash
##ENVIRONMENT SETTINGS; CHANGE WITH CAUTION
#SBATCH --export=NONE                #Do not propagate environment
#SBATCH --get-user-env=L             #Replicate login environment

##NECESSARY JOB SPECIFICATIONS
#SBATCH --job-name=Gesamtkunstwerk       #Set the job name to "JobExample2"
#SBATCH --time=72:00:00               #Set the wall clock limit to 6hr and 30min
#SBATCH --nodes=1                    #Request 1 node
#SBATCH --ntasks-per-node=21          #Request 8 tasks/cores per node
#SBATCH --cpus-per-task=1
#SBATCH --mem=80G                     #Request 8GB per node
#SBATCH --output=RunOut_KillerQueen.%j      #Send stdout/err to "Example2Out.[jobID]"
#SBATCH --partition=gpu

##OPTIONAL JOB SPECIFICATIONS
#SBATCH --account=145936021673      #Set billing account to 123456
##SBATCH --mail-type=ALL              #Send email on all job events
##SBATCH --mail-user=email_address    #Send all emails to email_address

source ~/SedonaRun
echo Source
export SEDONA_HOME=/scratch/user/u.xc93602/DLTD/SedonaMoreVer/sedona6GitUp2/sedona6
export OMP_NUM_THREADS=21

locate libgsl

/scratch/user/u.xc93602/DLTD/SedonaMoreVer/sedona6NLTE2/src/sedona6.ex param.lua
