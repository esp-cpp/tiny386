# bare-metal start for qemu-system-riscv32 -M virt: stack, FPU on, .bss cleared, main()
	.section .text.start
	.globl _start
_start:
	.option push
	.option norelax
	la gp, __global_pointer$
	.option pop
	la sp, __stack_top
	li t0, (1 << 13)          # mstatus.FS = initial: the FPU on
	csrs mstatus, t0
	csrwi fcsr, 0
	csrr t0, mhartid          # (another hart, -smp 2: behindsmp.c)
	bnez t0, 9f
	la t0, __bss_start
	la t1, __bss_end
1:	bgeu t0, t1, 2f
	sw zero, 0(t0)
	addi t0, t0, 4
	j 1b
2:	call __libc_init_array
	li a0, 0
	li a1, 0
	call main
	call exit
3:	j 3b
	.weak hart1
	.weak hart1_go
9:	la sp, __stack_top
	li t0, 8 << 20
	sub sp, sp, t0
	la t1, hart1_go           # (in .data: not cleared)
	beqz t1, 7f
8:	lw t0, 0(t1)
	beqz t0, 8b
	fence rw, rw
	call hart1
7:	j 7b
