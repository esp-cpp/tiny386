#!/bin/bash
# difftest.sh <first seed> <count> [iterations] [body length]: random programs (gen_rand32.py), each run with and
# without the recompiler (bench.elf, bench-jit.elf: build.sh first); prints each seed's result, the different ones
# kept in fail-<seed>/ (JIT_ELF: another build than bench-jit.elf to compare, e.g. the blocks without the recompiler)
R=$(cd "$(dirname "$0")" && pwd)
W=${W:-$R/work-$1}
mkdir -p $W
BIOS=${BIOS:?BIOS=<the folder with bios.bin, vgabios.bin, linuxstart.bin>}
cp $BIOS/bios.bin $BIOS/vgabios.bin $BIOS/linuxstart.bin $W/
cat > $W/rand.ini <<INI
[pc]
bios = bios.bin
vga_bios = vgabios.bin
linuxstart = linuxstart.bin
kernel = rand.bin
mem_size = 16M
vga_mem_size = 1M
[cpu]
gen = 5
fpu = 1
INI
# the reference: x87 by tiny386 when built so (X87= OUT=bench-nox87.elf build.sh), else the pre-decoded blocks
REF=bench.elf
[ -f $R/bench-nox87.elf ] && REF=bench-nox87.elf
# (REF_ELF: another reference, e.g. REP STOS MOVS, STI, POPF by fast_ops.h: OUT=bench-ref.elf build.sh -DPD_REP=0 -DPD_STI_POPF=0)
REF=${REF_ELF:-$REF}
bad=0
for seed in $(seq $1 $(($1 + $2 - 1))); do
  python3 -I $R/gen_rand32.py $seed $W/rand.bin ${3:-200} ${4:-300} > /dev/null
  a=$(cd $W && ELF=$REF EXTRA=DUMP=2228224 timeout 600 $R/run.sh $W/rand.ini 400 - 2>&1 | grep -E 'ram hash|dump' | tr '\n' ' ')
  b=$(cd $W && ELF=${JIT_ELF:-bench-jit.elf} EXTRA=DUMP=2228224 timeout 600 $R/run.sh $W/rand.ini 400 - 2>&1 | grep -E 'ram hash|dump|jit:' | tr '\n' ' ')
  if [ "${b#"$a"}" != "$b" ]; then
    echo "seed $seed: same ($a; $(echo "$b" | grep -o 'ran [0-9]* uops'))"
  else
    echo "seed $seed: DIFFERENT: $a | $b"
    mkdir -p $R/fail-$seed && cp $W/rand.bin $R/fail-$seed/
    bad=$((bad + 1))
  fi
done
echo "$bad different"
