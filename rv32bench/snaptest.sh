#!/bin/bash
# snaptest.sh <first seed> <count> [body length]: snapshots (pc_snapshot()) of random programs (gen_rand32.py), each at three
# places: the run that wrote one and went on, and the one that began with it, must end alike (registers, RAM, picture).
# SNAP_ELF: a build with -DPC_SNAPSHOT; or IMG=<disk image, a boot sector's>: that instead, for MILLIONS, at SEEDS' places
R=$(cd "$(dirname "$0")" && pwd)
W=${W:-$R/work-snap}; mkdir -p $W
BIOS=${BIOS:?BIOS=<the folder with bios.bin, vgabios.bin, linuxstart.bin>}
cp $BIOS/bios.bin $BIOS/vgabios.bin $BIOS/linuxstart.bin $W/
{ printf '[pc]\nbios = bios.bin\nvga_bios = vgabios.bin\nmem_size = 16M\nvga_mem_size = 1M\n'
  if [ -n "$IMG" ]; then echo "hda = disk.img"; else printf 'linuxstart = linuxstart.bin\nkernel = rand.bin\n'; fi
  printf '[cpu]\ngen = 5\nfpu = 1\n'; } > $W/rand.ini
[ -f $R/${SNAP_ELF:-bench-snap.elf} ] || { echo "no ${SNAP_ELF:-bench-snap.elf}"; exit 1; }
bad=0; same=0
ends() { (cd $W && ELF=${SNAP_ELF:-bench-snap.elf} EXTRA="DUMP=${DUMP:-2228224} $1" timeout 900 $R/run.sh $W/rand.ini ${MILLIONS:-400} - 2>&1 | tee last-$2.txt | grep -E 'ram hash|dump|done:|snapshot' | sed 's/ in [0-9.]* s.*//' | tr '\n' ' '); }
for seed in $(seq $1 $(($1 + $2 - 1))); do
  if [ -n "$IMG" ]; then cp "$IMG" $W/disk.img; else python3 -I $R/gen_rand32.py $seed $W/rand.bin 200 ${3:-300} > /dev/null; fi
  n=$(ends "" 0 | grep -o 'done: [0-9]*' | cut -c7-)
  [ -n "$n" ] || { echo "seed $seed: stops by itself (not counted)"; continue; }
  for k in 1 2 3; do
    at=$(python3 -c "import random; r = random.Random($seed * 10 + $k); print(int(max(1, int('${n:-1000}') // 1000) * r.uniform(0.02, 0.98)))")
    [ -n "$IMG" ] && cp "$IMG" $W/disk.img
    a=$(ends "SNAP_AT=$at" 1); b=$(ends "SNAP_LOAD=1" 2)
    if [ -n "$a" ] && [[ "$a" == *"written"*fine* ]] && [[ "$b" == *"read"*fine* ]] && [ "${a#*bytes }" = "${b#*bytes }" ]; then
      echo "seed $seed at $at of $((n / 1000)): same"; same=$((same + 1))
    else
      echo "seed $seed at $at: DIFFERENT: $a | $b"; bad=$((bad + 1))
    fi
  done
done
echo "$same the same, $bad different"
[ $bad = 0 ] && [ $same != 0 ]
