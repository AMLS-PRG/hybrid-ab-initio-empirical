for temp in 240 242 244 246 248 
do
	cp -r BASE ${temp}K
	cd ${temp}K
	sed -i "s/REPLACE/$temp/g" run-ase.py
	sbatch < job.sh
	cd ..
done
