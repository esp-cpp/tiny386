#!/bin/bash
# behindsmp.sh [first seed] [count] [rounds]: behindsmp.c under QEMU, on two harts (EXTRA: more flags for the compiler)
set -e
B=$(cd "$(dirname "$0")" && pwd)
T=${TMPDIR:-/tmp}/behindsmp.$$; mkdir -p $T; trap 'rm -rf $T' EXIT
ARCH="-march=rv32imafc_zicsr_zifencei -mabi=ilp32f"; CC=${CC:-riscv32-esp-elf-gcc}
F="$ARCH -O2 -g -std=gnu11 -w -ffunction-sections -fdata-sections -I$B/stub -I$B -I$B/.. -DBUILD_ESP32 -DDISK_UNDO -DIDE_ENABLE_WRITE_GATHER \
  -DIDE_ENABLE_READ_GATHER -DIDE_ENABLE_READ_HANDLE -DIDE_DISK_CACHE_KB=256 -DIDE_WRITE_BEHIND_KB=${QKB:-256}"
eval $CC $F $EXTRA -c $B/behindsmp.c -o $T/t.o
$CC $F -c $B/../pci.c -o $T/pci.o
$CC $ARCH -nostartfiles -T $B/link.ld -specs=semihost.specs -Wl,--gc-sections -o $T/behindsmp.elf $B/crt0.S $T/t.o $T/pci.o -lm > $T/link.txt 2>&1 || { grep -v RWX $T/link.txt; exit 1; }
cd $T
for s in $(seq ${1:-1} $((${1:-1} + ${2:-5} - 1))); do
  echo "$s ${3:-20}" > behindsmp.cfg
  timeout 300 qemu-system-riscv32 -M virt -smp 2 -cpu rv32 -accel tcg,thread=multi -m 512M -bios none -kernel behindsmp.elf -semihosting-config enable=on,target=native -nographic -monitor none -serial none
done
