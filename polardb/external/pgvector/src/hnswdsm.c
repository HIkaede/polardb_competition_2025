/*
 * hnswdsm.c - Persistent DSM for HNSW indexes
 *
 * Reuses the parallel build's DSM layout (HnswShared + hnswarea) but makes
 * it persistent by pinning the segment and storing the handle in metapage.
 */
#include "postgres.h"

#include "hnsw.h"
#include "storage/dsm.h"
#include "storage/shm_toc.h"
#include "utils/rel.h"

#define PARALLEL_KEY_HNSW_SHARED	UINT64CONST(0xA000000000000001)
#define PARALLEL_KEY_HNSW_AREA		UINT64CONST(0xA000000000000002)

/* This must match the magic number used by CreateParallelContext */
#define PARALLEL_MAGIC				0x50477c7c

/*
 * Pin the parallel build's DSM segment to make it persistent
 * Called after parallel build completes successfully
 */
void
HnswPinBuildDSM(dsm_segment *seg, Relation index)
{
	dsm_handle	handle;

	if (seg == NULL)
		return;

	/* Pin the segment so it survives process termination */
	handle = dsm_segment_handle(seg);
	dsm_pin_mapping(seg);
	dsm_pin_segment(seg);

	ereport(DEBUG1,
			(errmsg("pinned build DSM for hnsw index %s, handle: %u",
					RelationGetRelationName(index), handle)));
}

/*
 * Attach to persistent DSM using handle from metapage
 * Returns NULL if no DSM available
 */
HnswScanDSMHandle *
HnswAttachScanDSM(dsm_handle handle)
{
	dsm_segment *seg;
	HnswShared *shared;
	HnswScanDSMHandle *result;
	char	   *hnswarea;
	shm_toc    *toc;

	if (handle == DSM_HANDLE_INVALID)
	{
		ereport(WARNING, (errmsg("HNSW DSM: handle is DSM_HANDLE_INVALID")));
		return NULL;
	}

	/* Attach to DSM segment */
	seg = dsm_attach(handle);
	if (seg == NULL)
	{
		ereport(WARNING,
				(errmsg("HNSW DSM: failed to attach to DSM handle %u", handle)));
		return NULL;
	}

	/* Find shared data via TOC (same as parallel build) */
	toc = shm_toc_attach(PARALLEL_MAGIC, dsm_segment_address(seg));
	if (toc == NULL)
	{
		ereport(WARNING, (errmsg("HNSW DSM: failed to attach TOC for handle %u", handle)));
		dsm_detach(seg);
		return NULL;
	}

	shared = shm_toc_lookup(toc, PARALLEL_KEY_HNSW_SHARED, false);
	hnswarea = shm_toc_lookup(toc, PARALLEL_KEY_HNSW_AREA, false);

	ereport(WARNING,
			(errmsg("HNSW DSM: attached successfully - handle=%u, shared=%p, hnswarea=%p",
					handle, shared, hnswarea)));

	/* Increment active scan count atomically */
	pg_atomic_fetch_add_u32((pg_atomic_uint32 *) &shared->graphData.indtuples, 1);

	/* Create handle */
	result = (HnswScanDSMHandle *) palloc(sizeof(HnswScanDSMHandle));
	result->seg = seg;
	result->shared = shared;
	result->hnswarea = hnswarea;

	/* Check if entryPoint is valid */
	if (relptr_is_null(shared->graphData.entryPoint.relptr))
	{
		ereport(WARNING,
				(errmsg("HNSW DSM: entryPoint is NULL in shared memory")));
	}
	else
	{
		Size offset = relptr_offset(shared->graphData.entryPoint.relptr);
		ereport(WARNING,
				(errmsg("HNSW DSM: entryPoint offset=%zu, indtuples=%.0f",
						offset, shared->graphData.indtuples)));
	}

	ereport(DEBUG2,
			(errmsg("attached to DSM handle %u", handle)));

	return result;
}

/*
 * Detach from DSM after scan
 */
void
HnswDetachScanDSM(HnswScanDSMHandle *handle)
{
	if (handle == NULL)
		return;

	/* Decrement active scan count */
	pg_atomic_fetch_sub_u32((pg_atomic_uint32 *) &handle->shared->graphData.indtuples, 1);

	/* Detach from segment (segment stays pinned) */
	dsm_detach(handle->seg);

	pfree(handle);
}

/*
 * Unpin DSM when index is dropped
 */
void
HnswUnpinDSM(dsm_handle handle)
{
	dsm_segment *seg;

	if (handle == DSM_HANDLE_INVALID)
		return;

	/* Attach, unpin, and detach */
	seg = dsm_attach(handle);
	if (seg != NULL)
	{
		dsm_unpin_segment(handle);
		dsm_detach(seg);

		ereport(DEBUG1,
				(errmsg("unpinned DSM handle %u", handle)));
	}
}

/*
 * Get entry point element from DSM
 */
HnswElement
HnswGetEntryPointFromDSM(HnswScanDSMHandle *handle)
{
	HnswElement result;

	if (handle == NULL)
	{
		ereport(WARNING, (errmsg("HNSW DSM: GetEntryPoint called with NULL handle")));
		return NULL;
	}

	result = HnswPtrAccess(handle->hnswarea, handle->shared->graphData.entryPoint);

	if (result == NULL)
	{
		ereport(WARNING, (errmsg("HNSW DSM: entryPoint resolved to NULL")));
	}
	else
	{
		ereport(WARNING,
				(errmsg("HNSW DSM: entryPoint=%p, level=%d, heaptidsLength=%d, blkno=%u, offno=%u",
						result, result->level, result->heaptidsLength,
						result->blkno, result->offno)));
	}

	return result;
}
