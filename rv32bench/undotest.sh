#!/bin/bash
# undotest.sh [first seed] [count] [rounds]: undotest.c under QEMU
set -e
B=$(cd "$(dirname "$0")" && pwd)
T=${TMPDIR:-/tmp}/undotest.$$; mkdir -p $T; trap 'rm -rf $T' EXIT
ARCH="-march=rv32imafc_zicsr_zifencei -mabi=ilp32f"; CC=${CC:-riscv32-esp-elf-gcc}
F="$ARCH -O2 -g -std=gnu11 -Wall -Wno-unused-variable -ffunction-sections -fdata-sections -I$B -I$B/.. -DDISK_UNDO"
cd $T
$CC $F -DDU_TEST -c $B/../diskundo.c -o $T/du.o
$CC $F -c $B/undotest.c -o $T/t.o
$CC $ARCH -nostartfiles -T $B/link.ld -specs=semihost.specs -Wl,--gc-sections -o $T/undotest.elf $B/crt0.S $T/t.o $T/du.o -lm > link.txt 2>&1 || { grep -v RWX link.txt; exit 1; }
cd $T
for s in $(seq ${1:-1} $((${1:-1} + ${2:-10} - 1))); do
  echo "$s ${3:-300}" > undotest.cfg
  timeout 300 qemu-system-riscv32 -M virt -cpu rv32 -m 512M -bios none -kernel undotest.elf -semihosting-config enable=on,target=native -nographic -monitor none -serial none
done
