#!/bin/bash
# make_hpc_job.sh NAME HOURS "SEED:WORKERS:JOB JOB ..." ... : one hpc6a node running the shards of the named job files in
# one forked pool per export (all of one schedule per export), pools side by side. Claims the job files for NAME.
set -eu
cd /shared/b00090279/qcfs-speck
J=sweeps/specksim/jobs; name=$1; hours=$2; shift 2
[ "$hours" -le 30 ] || { echo "the QoS caps a job at 172,800 CPU-minutes: at most 30 h on 96 cores"; exit 1; }
pools=""; total=0; claimed=""
for grp in "$@"; do
  IFS=: read -r tag workers jobs <<< "$grp"
  exp=""; sch=""; T=""; shards=""
  for j in $jobs; do
    [ -f sweeps/specksim/claims/$j ] && { echo "$j already claimed: $(cat sweeps/specksim/claims/$j)"; exit 1; }
    squeue -u $USER -h -o %j | grep -qx "specksim-$j" && { echo "$j is running"; exit 1; }
    line=$(grep -oE "Speck/run/validate_pool.py [^ ]+ --T [0-9]+ --schedule [a-z]+" $J/$j.sh)
    e=$(echo $line | awk '{print $2}'); t=$(echo $line | awk '{print $4}'); s=$(echo $line | awk '{print $6}')
    [ -z "$exp" ] && { exp=$e; T=$t; sch=$s; }
    [ "$e $t $s" = "$exp $T $sch" ] || { echo "$j is $e $t $s, not $exp $T $sch"; exit 1; }
    shards="$shards $(grep -oE -- "--shards .* --fast" $J/$j.sh | sed -e "s/--shards //" -e "s/ --fast//")"
    claimed="$claimed $j"
  done
  n=$(echo $shards | wc -w); total=$((total + n))
  pools="$pools
# $tag: $exp T=$T $sch, jobs$(echo $jobs | sed 's/^/ /'), $n shards, $workers workers
/home/b00090279/specksim-venv/bin/python Speck/run/validate_pool.py $exp --T $T --schedule $sch --workers $workers --out-dir results/validate/campaign/sim --shards$shards --fast > logs/specksim/$name-$tag.log 2>&1 &"
done
cat > $J/$name.sh <<EOS
#!/bin/bash
#SBATCH --job-name=specksim-$name
#SBATCH --partition=hpc
#SBATCH --nodes=1
#SBATCH --cpus-per-task=96
#SBATCH --mem=0
#SBATCH --time=$hours:00:00
#SBATCH --output=logs/slurm/%x-%j.out
#SBATCH --no-requeue
#SBATCH --exclusive
set -u
cd /shared/b00090279/qcfs-speck
export CIFAR10_ROOT=/shared/b00090279/qcfs-speck/data/cifar10 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p results/validate/campaign/sim logs/slurm logs/specksim
lscpu | grep -E "Model name|^CPU\(s\)" > logs/specksim/$name.node.txt
$pools
wait
echo "done $name"
EOS
bash -n $J/$name.sh
for j in $claimed; do echo "$name $(date)" > sweeps/specksim/claims/$j; done
echo "$name: $total shards, claimed$claimed"
