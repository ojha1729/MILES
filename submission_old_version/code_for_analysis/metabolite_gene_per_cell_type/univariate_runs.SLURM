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

####array_values2=(2 17)
array_values2=(2 17)

### -------- Do not modify below here   -------- ####
for j in ${!array_values2[@]}
  do
	ct_num=${array_values2[$j]}
	cat > ${SLURM_SUBMIT_DIR}/slurm_files/univariate_${ct_num}.slurm << EOF
#!/bin/bash
#

#SBATCH -Jclust                                    
#SBATCH --account=gts-ssinha338-paid
#SBATCH -N1                    
#SBATCH --mem-per-cpu=6G     
#SBATCH -t1000  
#SBATCH -phive
#SBATCH -olog_exp.out

 
cd $SLURM_SUBMIT_DIR                            # Change to working directory
module load anaconda3/2022.05             # Load module dependencies

srun python univariate_classifier.py ${ct_num}


exit 0;

EOF

done



# Launch the job and then remove the temporarily created qsub file.

for j in ${!array_values2[@]}
  do
	ct_num=${array_values2[$j]}
	# This submits the single job to the resource manager
	  sbatch ${SLURM_SUBMIT_DIR}/slurm_files/univariate_${ct_num}.slurm
done



