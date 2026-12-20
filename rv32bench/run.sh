#!/bin/bash
# run.sh <ini> <millions> [dump]: bench.elf under QEMU in the ini's folder
B=$(cd "$(dirname "$0")" && pwd)
ini=$(cd "$(dirname "$1")" && pwd)/$(basename "$1")
cd "$(dirname "$ini")"
printf '%s %s %s %s\n' "$(basename "$ini")" "$2" "${3:--}" "${EXTRA:-}" > bench.cfg
exec qemu-system-riscv32 -M virt -cpu rv32 -m 512M -bios none -kernel $B/${ELF:-bench.elf} \
  -semihosting-config enable=on,target=native -nographic -monitor none -serial none
