#ifndef PC_H
#define PC_H

#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>

#if defined(USE_AMD64)
#include "amd64.h"
#else
#include "i386.h"
#endif
#include "i8259.h"
#include "i8254.h"
#include "ide.h"
#include "vga.h"
#include "i8042.h"
#include "misc.h"
#include "adlib.h"
#include "ne2000.h"
#include "i8257.h"
#include "sb16.h"
#include "pcspk.h"
#include "pci.h"
#include "ini.h"

/// Platform HAL
uint32_t get_uticks();
void *pcmalloc(long size);
void *bigmalloc(size_t size);
int load_rom(void *phys_mem, const char *file, uword addr, int backward);

/// PC
#if defined(USE_CPUABS)
#include "kvm.h"
typedef struct CPUABS CPU;
#else
#if defined(USE_AMD64)
typedef CPUAMD64 CPU;
#else
typedef CPUI386 CPU;
#endif
#endif

typedef struct {
	CPU *cpu;
	PicState2 *pic;
	PITState *pit;
	U8250 *serial;
	CMOS *cmos;
	IDEIFState *ide, *ide2;
	VGAState *vga;
	char *phys_mem;
	long phys_mem_size;
	char *vga_mem;
	int vga_mem_size;
	int64_t boot_start_time;

	SimpleFBDrawFunc *redraw;
	void *redraw_data;

	KBDState *i8042;
	PS2KbdState *kbd;
	PS2MouseState *mouse;
	AdlibState *adlib;
	NE2000State *ne2000;
	I8257State *isa_dma, *isa_hdma;
	SB16State *sb16;
	PCSpkState *pcspk;

	I440FXState *i440fx;
	PCIBus *pcibus;
	PCIDevice *pci_ide;
	PCIDevice *pci_vga;
	uword pci_vga_ram_addr;

	EMULINK *emulink;

	// non-owning strings
	const char *bios;
	const char *vga_bios;

	u8 port92;
	int shutdown_state;
	int reset_request;

	// non-owning strings
	const char *linuxstart;
	const char *kernel;
	const char *initrd;
	const char *cmdline;
	int enable_serial;
	int full_update;
	/* set by writes to the VGA (its memory, its ports, VBE's): what the screen shows may have changed (a
	   platform that shows frames only then clears it) */
	volatile int vga_dirty;
} PC;

// if filled by ini_parse(), all strings are malloc'd
typedef struct {
	const char *linuxstart;
	const char *kernel;
	const char *initrd;
	const char *cmdline;
	const char *bios;
	const char *vga_bios;
	long mem_size;
	long vga_mem_size;
	const char *disks[4];
	int iscd[4];
	const char *fdd[2];
	int fill_cmos;
	int width;
	int height;
	int cpu_gen;
	int fpu;
	int enable_serial;
	int vga_force_8dm;
	const char *cpuid_vendor; // amd64-specific for now
} PCConfig;

PC *pc_new(SimpleFBDrawFunc *redraw, void *redraw_data,
	   u8 *fb, PCConfig *conf);

void pc_vga_step(void *o);
void pc_step(PC *pc);

#ifdef PC_SNAPSHOT
#include "snapshot.h"
/* The machine written or read, between two pc_step()s and with no other task at its devices: 0, else -1. Its memory, and
 * all else of it. Read into a machine that pc_new() made from the same configuration: the memory first (after an error
 * load_bios_and_reset() still starts it, with that memory cleared), pc_snapshot() with SNAP_CHECK, then with SNAP_LOAD */
int pc_snapshot_memory(PC *pc, Snapshot *sn);
int pc_snapshot(PC *pc, Snapshot *sn);
/* the platform's: get_uticks() is this now, and goes on from it */
void set_uticks(uint32_t now);
#endif

void mixer_callback(void *opaque, uint8_t *stream, int free);

int parse_conf_ini(void* user, const char* section,
		   const char* name, const char* value);
void load_bios_and_reset(PC *pc);

#endif /* PC_H */
