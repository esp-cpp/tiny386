#ifndef SNAPSHOT_H
#define SNAPSHOT_H

#include <stddef.h>
#include <stdint.h>

/* The machine's state, written to or read from anywhere (PC_SNAPSHOT; pc_snapshot() in pc.h).
 *
 * Each device has one function for both ways, <device>_snapshot(its state, sn): it names its fields in their order.
 * Host pointers aren't among them, nor anything that depends on where the program's code is, so that another build can
 * read it: a snapshot goes into a machine just made by pc_new() from the same configuration. A device whose fields
 * change gets another version at its snap_section(): older snapshots are refused then, not misread. */
typedef struct Snapshot {
	int loading;       /* 0: the fields are written, 1: read */
	int error;         /* set once, nothing more is written or read then */
	int (*io)(void *user, void *data, size_t size);   /* all of them: 0 */
	void *user;
} Snapshot;

static inline void snap_bytes(Snapshot *sn, void *p, size_t size)
{
	if (!sn->error && size && sn->io(sn->user, p, size))
		sn->error = 1;
}

#define SNAP(x) snap_bytes(sn, &(x), sizeof(x))

/* a section's begin; 0 if what is read isn't it */
static inline int snap_section(Snapshot *sn, const char tag[4], uint32_t version)
{
	uint32_t want = (uint8_t)tag[0] | (uint8_t)tag[1] << 8 | (uint8_t)tag[2] << 16 | (uint32_t)(uint8_t)tag[3] << 24;
	uint32_t have[2] = { want, version };
	SNAP(have);
	if (have[0] != want || have[1] != version)
		sn->error = 1;
	return !sn->error;
}

/* something of the configuration, which must be the same: x is written, compared when read */
static inline void snap_same(Snapshot *sn, uint32_t x)
{
	uint32_t have = x;
	SNAP(have);
	if (have != x)
		sn->error = 1;
}

#endif
