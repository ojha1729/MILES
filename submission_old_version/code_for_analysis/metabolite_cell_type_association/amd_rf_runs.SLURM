#!/bin/bash
########################################################
# job_builder.sh

# # Allow the builder script to work on the file system
# chmod +x job_builder.sh
#
# # Run the job builder
# ./job_builder.sh
########################################################

#SBATCH -Jmain                                    
#SBATCH --account=gts-ssinha338-paid
#SBATCH -N1                    
#SBATCH --mem-per-cpu=1G     
#SBATCH -t30  
#SBATCH -phive
#SBATCH -olog.out

### Builds the job index

array_values2=(1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17)

### -------- Do not modify below here   -------- ####
for j in ${!array_values2[@]}
  do
	ct_num=${array_values2[$j]}
	cat > ${SLURM_SUBMIT_DIR}/slurm_files/ct_${ct_num}.slurm << EOF
#!/bin/bash
#

#SBATCH -Jbrain_job                    # Job name
#SBATCH --account=gts-ssinha338-paid                 # charge account
#SBATCH -C cpu-amd
#SBATCH --ntasks=1 --cpus-per-task=128
#SBATCH --mem=0                        # Memory per core
#SBATCH -t600                                    # Duration of the job (Ex: 15 mins)
#SBATCH -qinferno                               # QOS Name
#SBATCH -ologs/amd_jobs.out                         # Combined output and error messages file
 
cd $SLURM_SUBMIT_DIR                            # Change to working directory
module load anaconda3/2022.05.0.1                # Load module dependencies

conda init bash
conda activate myenv
srun --cpus-per-task 128 python -u metab_classifier_amd.py ${ct_num}



exit 0;

EOF

done



# Launch the job and then remove the temporarily created qsub file.

for j in ${!array_values2[@]}
  do
  ct_num=${array_values2[$j]}
	# This submits the single job to the resource manager
	  sbatch ${SLURM_SUBMIT_DIR}/slurm_files/ct_${ct_num}.slurm
done



