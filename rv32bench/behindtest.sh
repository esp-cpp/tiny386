#!/bin/bash
# behindtest.sh [first seed] [count] [rounds]: behindtest.c under QEMU (EXTRA: more flags for the compiler), every other seed with
# the PC core's queue, the rest with half of it
set -e
B=$(cd "$(dirname "$0")" && pwd)
T=${TMPDIR:-/tmp}/behindtest.$$; mkdir -p $T; trap 'rm -rf $T' EXIT
ARCH="-march=rv32imafc_zicsr_zifencei -mabi=ilp32f"; CC=${CC:-riscv32-esp-elf-gcc}
F="$ARCH -O2 -g -std=gnu11 -w -ffunction-sections -fdata-sections -I$B/stub -I$B -I$B/.. -DBUILD_ESP32 -DDISK_UNDO -DIDE_ENABLE_WRITE_GATHER \
  -DIDE_ENABLE_READ_GATHER -DIDE_ENABLE_READ_HANDLE -DIDE_DISK_CACHE_KB=${KB:-256} $EXTRA"
$CC $F -DDU_TEST -c ${DU:-$B/../diskundo.c} -o $T/du.o
$CC $F -c $B/../pci.c -o $T/pci.o
for q in 128 256; do
  eval $CC $F -DIDE_WRITE_BEHIND_KB=$q -c ${SRC:-$B/behindtest.c} -o $T/t$q.o
  $CC $ARCH -nostartfiles -T $B/link.ld -specs=semihost.specs -Wl,--gc-sections -o $T/$q.elf $B/crt0.S $T/t$q.o $T/du.o $T/pci.o -lm > $T/link.txt 2>&1 || { grep -v RWX $T/link.txt; exit 1; }
done
cd $T
for s in $(seq ${1:-1} $((${1:-1} + ${2:-10} - 1))); do
  echo "$s ${3:-300}" > behindtest.cfg
  timeout 300 qemu-system-riscv32 -M virt -cpu rv32 -m 512M -bios none -kernel $((128 << (s & 1))).elf -semihosting-config enable=on,target=native -nographic -monitor none -serial none
done
