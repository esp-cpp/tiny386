#ifndef IDE_H
#define IDE_H
/*
 * IDE emulation
 * 
 * Copyright (c) 2003-2016 Fabrice Bellard
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
 * THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
 * THE SOFTWARE.
 */

typedef struct BlockDevice BlockDevice;

typedef struct IDEIFState IDEIFState;

IDEIFState *ide_allocate(int irq, void *pic, void (*set_irq)(void *pic, int irq, int level));
int ide_attach(IDEIFState *s, int drive, const char *filename);
int ide_attach_cd(IDEIFState *s, int drive, const char *filename);
void ide_change_cd(IDEIFState *sif, int drive, const char *filename);
/* DISK_UNDO: a way back for the image of a hard disk (diskundo.h), before the machine runs: 0; -1: none for this one */
struct DiskUndo;
int ide_set_undo(IDEIFState *s, int drive, struct DiskUndo *undo);
/* its image's writes are on the card, its file's time is the last one's: 0 */
int ide_sync(IDEIFState *s, int drive);

/* IDE_WRITE_BEHIND_KB: the writes to the hard disks' images wait in memory (that many KB), and another thread puts them on
 * the card, in their order; if the power goes, the last ones are missing. Before the machine runs: 0, or -1: no memory, and
 * each is written at once. wake() is called when a write waits, nap() sleeps a millisecond or so; both by either thread */
int ide_behind_start(void (*wake)(void), void (*nap)(void));
/* The other thread's, again and again: one write that waits. 0: none does, or the card doesn't take it */
int ide_behind_work(void);
/* The other thread's, a second or so after a 0, when nothing woke it: 1: the card didn't take a write, and it's tried again
 * from now on (the guest may not write again for long) */
int ide_behind_again(void);
/* The CPU's thread: until none waits: 0; -1: the card doesn't take one (it still waits) */
int ide_behind_flush(void);
/* When neither thread runs any more, before the images are synced or closed: the rest; each write is written at once from then
 * on. How many the card didn't take (ide_sync() fails for their images) */
int ide_behind_end(void);

void ide_data_writew(void *opaque, uint32_t val);
uint32_t ide_data_readw(void *opaque);

void ide_data_writel(void *opaque, uint32_t val);
uint32_t ide_data_readl(void *opaque);

int ide_data_write_string(void *opaque, uint8_t *buf, int size, int count);
int ide_data_read_string(void *opaque, uint8_t *buf, int size, int count);

void ide_ioport_write(void *opaque, uint32_t offset, uint32_t val);
uint32_t ide_ioport_read(void *opaque, uint32_t offset);

void ide_cmd_write(void *opaque, uint32_t val);
uint32_t ide_status_read(void *opaque);

#include "pci.h"
PCIDevice *piix3_ide_init(PCIBus *pci_bus, int devfn);

void ide_fill_cmos(IDEIFState *s, void *cmos,
                   uint8_t (*set)(void *cmos, int addr, uint8_t val));
#endif /* IDE_H */
