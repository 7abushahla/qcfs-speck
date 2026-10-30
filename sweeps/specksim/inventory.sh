#!/bin/bash
# Per job file: cell, shards done/total, claimed by, running. One line per job, then a summary per cell of the open jobs.
cd /shared/b00090279/qcfs-speck
SIM=results/validate/campaign/sim
run=$(squeue -u $USER -h -o %j | sed 's/specksim-//')
for f in sweeps/specksim/jobs/f*.sh; do
  n=$(basename ${f%.sh})
  cell=$(grep -oE "test_vgg[0-9a-z]+_L[0-9]+_s[0-9]+.pt --T [0-9]+ --schedule [a-z]+" $f | head -1 | awk '{print $1"/"$5}' | sed -e 's/test_//' -e 's/.pt//')
  tot=0; done_=0
  for sh in $(grep -oE '"results/validate/campaign/test_[^ ]+ [0-9]+ [0-9]+ [0-9]+ [a-z]+ [^"]+"' $f | tr -d '"' | awk '{print $6}'); do
    tot=$((tot+1)); [ -f $SIM/$sh.json ] && done_=$((done_+1)); done
  cl=$( [ -f sweeps/specksim/claims/$n ] && head -c 12 sweeps/specksim/claims/$n | awk '{print $1}' || echo -)
  r=$(echo "$run" | grep -qx $n && echo R || echo -)
  echo "$n $cell $done_/$tot $cl $r"
done > /tmp/inv_$USER.txt
echo "== open jobs (not done, not claimed, not running) per cell"
awk '{split($3,a,"/"); if (a[1]<a[2] && $4=="-" && $5=="-") {c[$2]++; s[$2]+=a[2]-a[1]; if (!($2 in lo)) lo[$2]=$1; hi[$2]=$1}} END {for (k in c) print k, c[k], "jobs", s[k], "shards", lo[k]"-"hi[k]}' /tmp/inv_$USER.txt | sort -t_ -k2
echo "== running"; awk '$5=="R"' /tmp/inv_$USER.txt | awk '{print $1, $2, $3}' | tr "\n" ";"; echo
echo "== claimed, not done"; awk '{split($3,a,"/"); if ($4!="-" && a[1]<a[2]) print $1, $2, $3, $4}' /tmp/inv_$USER.txt | awk '{c[$2" "$4]++} END {for (k in c) print k, c[k]}'
