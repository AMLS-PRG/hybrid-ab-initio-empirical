for temp in 262 264 266 268 270
do
	cp -r BASE ${temp}K
	cd ${temp}K
	sed -i "s/REPLACE/$temp/g" run-ase.py
	sbatch < job.sh
	cd ..
done
