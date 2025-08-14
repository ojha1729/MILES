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

array_values=`seq 1 334`

### -------- Do not modify below here   -------- ####
for metab_set in ${array_values[@]}
  do
	cat > ${SLURM_SUBMIT_DIR}/slurm_files/bulk_${metab_set}.slurm << EOF
#!/bin/bash
#

#SBATCH -Jbrain_job                    # Job name
#SBATCH --account=gts-ssinha338-paid                 # charge account
#SBATCH -C cpu-amd
#SBATCH --ntasks=1 --cpus-per-task=128
#SBATCH --mem=0                        # Memory per core
#SBATCH -t10                                    # Duration of the job (Ex: 15 mins)
#SBATCH -qinferno                               # QOS Name
#SBATCH -ologs/amd_jobs.out                         # Combined output and error messages file
 
cd $SLURM_SUBMIT_DIR                            # Change to working directory
module load anaconda3/2022.05.0.1                # Load module dependencies

conda init bash
conda activate myenv
srun --cpus-per-task 128 python -u bulk_ct_prop_classifier_amd.py ${metab_set}

exit 0;

EOF

done



# Launch the job and then remove the temporarily created qsub file.


for metab_set in ${array_values[@]}
  do
	# This submits the single job to the resource manager
	  sbatch ${SLURM_SUBMIT_DIR}/slurm_files/bulk_${metab_set}.slurm
done



