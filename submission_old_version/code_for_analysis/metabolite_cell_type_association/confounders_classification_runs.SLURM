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

#SBATCH -Jclust                                    
#SBATCH --account=gts-ssinha338-paid
#SBATCH -N1                    
#SBATCH --mem-per-cpu=6G     
#SBATCH -t1000  
#SBATCH -phive
#SBATCH -olog_exp.out
#SBATCH --mail-type=FAIL
#SBATCH --mail-user=oabhishek3@gatech.edu

 
cd $SLURM_SUBMIT_DIR                            # Change to working directory
module load anaconda3/2022.05             # Load module dependencies

conda activate myenv
srun python metab_confounders_classifer.py ${metab_set}


exit 0;

EOF

done



# Launch the job and then remove the temporarily created qsub file.


for metab_set in ${array_values[@]}
  do
	# This submits the single job to the resource manager
	  sbatch ${SLURM_SUBMIT_DIR}/slurm_files/bulk_${metab_set}.slurm
done



