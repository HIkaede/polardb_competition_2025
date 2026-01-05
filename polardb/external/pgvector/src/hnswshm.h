/*
 * hnswshm.h - HNSW Shared Memory Graph for High-Performance Queries
 * 
 * This module implements a shared memory cache for HNSW indexes to achieve
 * zero disk I/O and near-zero latency queries in competition scenarios.
 * 
 * Design Goals:
 * - Zero disk I/O during queries (all data in shared memory)
 * - Cache-friendly memory layout (contiguous arrays, SIMD-aligned vectors)
 * - Minimal locking overhead (optimized for read-heavy workloads)
 * - Simple invalidation strategy (suitable for competition with few writes)
 */

#ifndef HNSWSHM_H
#define HNSWSHM_H

#include "postgres.h"
#include "storage/dsm.h"
#include "storage/lwlock.h"
#include "storage/shmem.h"
#include "storage/spin.h"
#include "utils/rel.h"
#include "hnsw.h"

/* Magic number for shared memory validation */
#define HNSW_SHM_MAGIC		0x484E5357  /* "HNSW" in hex */
#define HNSW_SHM_VERSION	1

/* Maximum supported levels (same as HNSW) */
#define HNSW_SHM_MAX_LEVEL	16

/* Alignment for SIMD operations */
#define HNSW_SHM_ALIGN		16

/*
 * HnswShmGraph - Shared memory graph header
 * 
 * This structure is placed at the beginning of the shared memory segment.
 * All offsets are relative to the start of this structure.
 */
typedef struct HnswShmGraph
{
	/* Identification and validation */
	uint32		magic;				/* HNSW_SHM_MAGIC */
	uint32		version;			/* HNSW_SHM_VERSION */
	Oid			indexOid;			/* Index OID for identification */
	
	/* Graph parameters */
	int			numElements;		/* Total number of elements */
	int			m;					/* M parameter */
	int			dimensions;			/* Vector dimensions */
	int			maxLevel;			/* Maximum level in graph */
	int			entryPointIdx;		/* Entry point element index */
	
	/* Memory layout */
	Size		totalSize;			/* Total shared memory size */
	Size		elementsOffset;		/* Offset to HnswShmElement array */
	Size		neighborsOffset;	/* Offset to neighbors data */
	Size		vectorsOffset;		/* Offset to vector data */
	Size		heaptidsOffset;		/* Offset to HeapTID data */
	Size		bqOffset;			/* Offset to BQ fingerprints data */
	
	/* BQ filtering parameters */
	int			bqNumBlocks;		/* Number of uint64 blocks per BQ fingerprint */
	bool		bqEnabled;			/* Whether BQ fingerprints are available */
	bool		isHalfvec;			/* Whether vectors are HalfVector type */
	
	/* Synchronization (minimal for competition) */
	slock_t		lock;				/* Spinlock for updates */
	pg_atomic_uint32 refcount;		/* Reference count */
	bool		valid;				/* Is graph valid? */
	int64		loadedTuples;		/* Number of tuples when loaded */
	
	/* Padding to cache line boundary (64 bytes) */
	char		padding[3];
} HnswShmGraph;

/*
 * HnswShmElement - Element representation in shared memory
 * 
 * Uses offsets instead of pointers for position-independent access.
 */
typedef struct HnswShmElement
{
	/* Identification */
	uint32		hash;				/* Element hash for quick comparison */
	uint8		level;				/* Maximum level for this element */
	uint8		heaptidsLength;		/* Number of HeapTIDs */
	uint8		deleted;			/* Deleted flag */
	uint8		_padding1;
	
	/* Block/offset for returning results */
	BlockNumber blkno;				/* Original block number */
	OffsetNumber offno;				/* Original offset number */
	uint16		_padding2;
	
	/* Offsets relative to graph base */
	Size		vectorOffset;		/* Offset to vector data */
	Size		heaptidsOffset;		/* Offset to HeapTID array */
	Size		bqOffset;			/* Offset to BQ fingerprint (0 if not available) */
	
	/* Neighbor offsets for each level (up to HNSW_SHM_MAX_LEVEL levels) */
	Size		neighborOffsets[HNSW_SHM_MAX_LEVEL];
	
} HnswShmElement;

/*
 * HnswShmNeighbors - Neighbors array for one level
 * 
 * Variable-length structure. Indices are element array indices (not offsets).
 */
typedef struct HnswShmNeighbors
{
	uint16		count;				/* Number of neighbors */
	uint16		_padding;
	uint32		indices[FLEXIBLE_ARRAY_MEMBER];	/* Element indices */
} HnswShmNeighbors;

/*
 * HnswShmHandle - Per-backend handle to shared memory graph
 * 
 * Cached locally to avoid repeated DSM lookups.
 */
typedef struct HnswShmHandle
{
	Oid			indexOid;			/* Cached index OID */
	dsm_segment *segment;			/* DSM segment handle */
	HnswShmGraph *graph;			/* Pointer to graph header */
	bool		attached;			/* Is segment attached? */
} HnswShmHandle;

/*
 * Inline helper functions
 */

/* Get pointer from offset */
static inline void *
HnswShmGetPtr(HnswShmGraph *graph, Size offset)
{
	if (offset == 0)
		return NULL;
	return (char *) graph + offset;
}

/* Get element by index */
static inline HnswShmElement *
HnswShmGetElement(HnswShmGraph *graph, int idx)
{
	HnswShmElement *elements = (HnswShmElement *) HnswShmGetPtr(graph, graph->elementsOffset);
	if (idx < 0 || idx >= graph->numElements)
		return NULL;
	return &elements[idx];
}

/* Get neighbors for element at specific level */
static inline HnswShmNeighbors *
HnswShmGetNeighbors(HnswShmGraph *graph, HnswShmElement *elem, int level)
{
	if (level > elem->level)
		return NULL;
	return (HnswShmNeighbors *) HnswShmGetPtr(graph, elem->neighborOffsets[level]);
}

/* Get vector data for element */
static inline Datum
HnswShmGetVector(HnswShmGraph *graph, HnswShmElement *elem)
{
	return PointerGetDatum(HnswShmGetPtr(graph, elem->vectorOffset));
}

/* Get HeapTIDs for element */
static inline ItemPointerData *
HnswShmGetHeapTids(HnswShmGraph *graph, HnswShmElement *elem)
{
	return (ItemPointerData *) HnswShmGetPtr(graph, elem->heaptidsOffset);
}

/* Get BQ fingerprint for element */
static inline uint64 *
HnswShmGetBqCode(HnswShmGraph *graph, HnswShmElement *elem)
{
	if (elem->bqOffset == 0)
		return NULL;
	return (uint64 *) HnswShmGetPtr(graph, elem->bqOffset);
}

/*
 * Function declarations
 */

/* Initialization and cleanup */
extern void HnswShmInit(void);

/* Loading and unloading */
extern HnswShmGraph *HnswShmLoad(Relation index);
extern void HnswShmUnload(Oid indexOid);
extern void HnswShmInvalidate(Oid indexOid);

/* Getting cached graph */
extern HnswShmGraph *HnswShmGet(Relation index);
extern bool HnswShmIsAvailable(Relation index);

/* Search in shared memory graph */
extern List *HnswShmSearchLayer(HnswShmGraph *graph, HnswQuery *q, 
								List *ep, int ef, int lc, 
								Relation index, HnswSupport *support, 
								int m, visited_hash *v, 
								pairingheap **discarded, 
								bool initVisited, int64 *tuples,
								int patience);

/* Entry point lookup in shared memory */
extern HnswSearchCandidate *HnswShmGetEntryCandidate(HnswShmGraph *graph,
													 HnswQuery *q,
													 Relation index,
													 HnswSupport *support);

/* Utility functions */
extern Size HnswShmEstimateSize(Relation index);
extern bool HnswShmEnabled(Relation index);

#endif							/* HNSWSHM_H */
