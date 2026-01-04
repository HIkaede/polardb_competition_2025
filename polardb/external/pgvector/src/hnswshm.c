/*
 * hnswshm.c - HNSW Shared Memory Graph Implementation
 * 
 * This module provides shared memory caching for HNSW indexes to achieve
 * zero disk I/O queries. Optimized for competition scenarios with:
 * - Read-heavy workloads
 * - Large indexes that fit in memory
 * - Minimal write operations
 */

#include "postgres.h"

#include <math.h>
#include <string.h>

#include "access/heapam.h"
#include "catalog/pg_type_d.h"
#include "lib/pairingheap.h"
#include "miscadmin.h"
#include "storage/bufmgr.h"
#include "storage/dsm.h"
#include "storage/ipc.h"
#include "storage/lwlock.h"
#include "storage/shmem.h"
#include "utils/memutils.h"
#include "utils/rel.h"

#include "hnsw.h"
#include "hnswshm.h"
#include "vector.h"

/*
 * Global shared memory handle cache (per-backend)
 * Uses simple single-entry cache since competition typically uses one index
 * IMPORTANT: This is NOT shared between backends! Each backend must reload.
 */
static HnswShmHandle shmHandle;
static bool shmHandleInitialized = false;

/*
 * Reset the shared memory handle to uninitialized state
 * Called on backend startup or when cache needs to be cleared
 */
static void
ResetShmHandle(void)
{
	shmHandle.indexOid = InvalidOid;
	shmHandle.segment = NULL;
	shmHandle.graph = NULL;
	shmHandle.attached = false;
	shmHandleInitialized = false;
}

/*
 * Validate that a DSM segment is still accessible
 * Note: If the segment is truly invalid, accessing it may crash.
 * This function performs basic sanity checks only.
 */
static bool
ValidateDsmSegment(dsm_segment *segment, HnswShmGraph *graph)
{
	if (segment == NULL || graph == NULL)
		return false;
	
	/* Check magic number and version */
	if (graph->magic != HNSW_SHM_MAGIC)
		return false;
	if (graph->version != HNSW_SHM_VERSION)
		return false;
	if (!graph->valid)
		return false;
	
	return true;
}

/*
 * Read DSM handle from metadata page
 */
static dsm_handle
ReadDsmHandleFromMeta(Relation index)
{
	Buffer		metaBuf;
	Page		metaPage;
	HnswMetaPage metap;
	dsm_handle	handle;
	
	metaBuf = ReadBuffer(index, HNSW_METAPAGE_BLKNO);
	LockBuffer(metaBuf, BUFFER_LOCK_SHARE);
	metaPage = BufferGetPage(metaBuf);
	metap = HnswPageGetMeta(metaPage);
	
	handle = metap->shmHandle;
	
	UnlockReleaseBuffer(metaBuf);
	
	return handle;
}

/*
 * Write DSM handle to metadata page
 */
static void
WriteDsmHandleToMeta(Relation index, dsm_handle handle)
{
	Buffer		metaBuf;
	Page		metaPage;
	HnswMetaPage metap;
	
	metaBuf = ReadBuffer(index, HNSW_METAPAGE_BLKNO);
	LockBuffer(metaBuf, BUFFER_LOCK_EXCLUSIVE);
	metaPage = BufferGetPage(metaBuf);
	metap = HnswPageGetMeta(metaPage);
	
	metap->shmHandle = handle;
	MarkBufferDirty(metaBuf);
	
	UnlockReleaseBuffer(metaBuf);
	
	elog(LOG, "HnswShm: [PID %d] Stored DSM handle %u in metadata for index %u",
		 MyProcPid, handle, RelationGetRelid(index));
}

/* 
 * DSM handle storage in shared memory for cross-backend access
 * Simple approach: store in a file or use a naming convention
 */
typedef struct HnswShmRegistry
{
	Oid			indexOid;
	dsm_handle	handle;
	bool		inUse;
} HnswShmRegistry;

/* TID to element index mapping entry */
typedef struct TidIdxEntry
{
	ItemPointerData tid;
	int idx;
} TidIdxEntry;

/* Maximum number of cached indexes (simple fixed array) */
#define HNSW_SHM_MAX_INDEXES 16

/*
 * Comparison functions for search heaps
 */
static int
ShmCompareNearestCandidates(const pairingheap_node *a, const pairingheap_node *b, void *arg)
{
	const HnswSearchCandidate *ca = HnswGetSearchCandidateConst(c_node, a);
	const HnswSearchCandidate *cb = HnswGetSearchCandidateConst(c_node, b);

	/* Min-heap: smaller distance is better */
	if (ca->distance < cb->distance)
		return 1;
	if (ca->distance > cb->distance)
		return -1;
	return 0;
}

static int
ShmCompareFurthestCandidates(const pairingheap_node *a, const pairingheap_node *b, void *arg)
{
	const HnswSearchCandidate *ca = HnswGetSearchCandidateConst(w_node, a);
	const HnswSearchCandidate *cb = HnswGetSearchCandidateConst(w_node, b);

	/* Max-heap: larger distance is worse */
	if (ca->distance < cb->distance)
		return -1;
	if (ca->distance > cb->distance)
		return 1;
	return 0;
}

/*
 * Initialize the shared memory registry
 * Called from _PG_init or shmem startup hook
 */
void
HnswShmInit(void)
{
	/* Nothing to do - we use DSM which doesn't need pre-allocation */
}

/*
 * Check if shared memory is enabled for this index
 */
bool
HnswShmEnabled(Relation index)
{
	HnswOptions *opts = (HnswOptions *) index->rd_options;
	
	if (opts && opts->shm)
		return true;
	return false;
}

/*
 * Estimate shared memory size needed for the index
 */
Size
HnswShmEstimateSize(Relation index)
{
	Buffer		buf;
	Page		page;
	HnswMetaPage metap;
	int			m;
	int			dimensions;
	Size		numElements;
	Size		size;
	Size		vectorSize;
	Size		neighborsSize;
	
	/* Read metadata */
	buf = ReadBuffer(index, HNSW_METAPAGE_BLKNO);
	LockBuffer(buf, BUFFER_LOCK_SHARE);
	page = BufferGetPage(buf);
	metap = HnswPageGetMeta(page);
	
	m = metap->m;
	dimensions = metap->dimensions;
	
	UnlockReleaseBuffer(buf);
	
	/* Estimate element count from relation size */
	numElements = RelationGetNumberOfBlocks(index) * 2;  /* rough estimate */
	
	/* Calculate sizes */
	/* Header */
	size = MAXALIGN(sizeof(HnswShmGraph));
	
	/* Elements array */
	size += MAXALIGN(sizeof(HnswShmElement) * numElements);
	
	/* Neighbors: each element has level+1 neighbor arrays */
	/* Worst case: all at max level with 2*m neighbors per level */
	neighborsSize = (sizeof(HnswShmNeighbors) + sizeof(uint32) * m * 2) * numElements * 2;
	size += MAXALIGN(neighborsSize);
	
	/* Vectors: each vector is dimensions * sizeof(float) + header */
	vectorSize = (VARHDRSZ + sizeof(float) * dimensions) * numElements;
	size += MAXALIGN(vectorSize);
	
	/* HeapTIDs */
	size += MAXALIGN(sizeof(ItemPointerData) * HNSW_HEAPTIDS * numElements);
	
	return size;
}

/*
 * Build TID to index mapping by scanning all element pages
 */
static HTAB *
BuildTidToIdxMap(Relation index, int *numElements)
{
	HASHCTL		hashctl;
	HTAB	   *tidToIdx;
	BlockNumber blkno;
	BlockNumber nblocks;
	int			idx = 0;
	
	memset(&hashctl, 0, sizeof(hashctl));
	hashctl.keysize = sizeof(ItemPointerData);
	hashctl.entrysize = sizeof(TidIdxEntry);
	hashctl.hcxt = CurrentMemoryContext;
	
	tidToIdx = hash_create("TID to Index", 10000, &hashctl, 
						   HASH_ELEM | HASH_BLOBS | HASH_CONTEXT);
	
	nblocks = RelationGetNumberOfBlocks(index);
	
	/* Scan all pages to find elements */
	for (blkno = HNSW_HEAD_BLKNO; blkno < nblocks; blkno++)
	{
		Buffer		buf;
		Page		page;
		OffsetNumber maxoff;
		
		buf = ReadBuffer(index, blkno);
		LockBuffer(buf, BUFFER_LOCK_SHARE);
		page = BufferGetPage(buf);
		maxoff = PageGetMaxOffsetNumber(page);
		
		for (OffsetNumber off = FirstOffsetNumber; off <= maxoff; off++)
		{
			ItemId		itemid = PageGetItemId(page, off);
			HnswElementTuple etup;
			
			if (!ItemIdIsUsed(itemid))
				continue;
			
			etup = (HnswElementTuple) PageGetItem(page, itemid);
			
			if (HnswIsElementTuple(etup))
			{
				ItemPointerData tid;
				TidIdxEntry *entry;
				bool found;
				
				ItemPointerSet(&tid, blkno, off);
				entry = hash_search(tidToIdx, &tid, HASH_ENTER, &found);
				entry->idx = idx++;
			}
		}
		
		UnlockReleaseBuffer(buf);
	}
	
	*numElements = idx;
	return tidToIdx;
}

/*
 * Load HNSW graph into shared memory
 */
HnswShmGraph *
HnswShmLoad(Relation index)
{
	dsm_segment *segment;
	HnswShmGraph *graph;
	HnswShmElement *elements;
	Size		totalSize;
	Size		currentOffset;
	Size		vectorOffset;
	Size		heaptidsOffset;
	Size		neighborsOffset;
	Size		vecOff;
	Size		tidOff;
	Size		nbrOff;
	Buffer		metaBuf;
	Page		metaPage;
	HnswMetaPage metap;
	int			m;
	int			dimensions;
	int			numElements;
	int			idx;
	BlockNumber nblocks;
	BlockNumber blkno;
	HTAB	   *tidToIdx;
	MemoryContext oldCtx;
	MemoryContext loadCtx;
	
	elog(LOG, "HnswShm: [PID %d] Loading index %u into shared memory", 
		 MyProcPid, RelationGetRelid(index));
	
	/* Read metadata */
	metaBuf = ReadBuffer(index, HNSW_METAPAGE_BLKNO);
	LockBuffer(metaBuf, BUFFER_LOCK_SHARE);
	metaPage = BufferGetPage(metaBuf);
	metap = HnswPageGetMeta(metaPage);
	
	if (metap->magicNumber != HNSW_MAGIC_NUMBER)
	{
		UnlockReleaseBuffer(metaBuf);
		elog(ERROR, "HnswShm: Invalid HNSW index");
	}
	
	m = metap->m;
	dimensions = metap->dimensions;
	
	UnlockReleaseBuffer(metaBuf);
	
	/* Create temporary memory context for loading */
	loadCtx = AllocSetContextCreate(CurrentMemoryContext,
									"HnswShm Load",
									ALLOCSET_DEFAULT_SIZES);
	oldCtx = MemoryContextSwitchTo(loadCtx);
	
	/* Build TID to index mapping */
	tidToIdx = BuildTidToIdxMap(index, &numElements);
	
	if (numElements == 0)
	{
		MemoryContextSwitchTo(oldCtx);
		MemoryContextDelete(loadCtx);
		elog(LOG, "HnswShm: [PID %d] Index is empty", MyProcPid);
		return NULL;
	}
	
	elog(LOG, "HnswShm: [PID %d] VERSION_FIX_20260104_V2 - Found %d elements", MyProcPid, numElements);
	
	/* Calculate total size needed */
	totalSize = MAXALIGN(sizeof(HnswShmGraph));
	
	/* Elements offset */
	currentOffset = totalSize;
	totalSize += MAXALIGN(sizeof(HnswShmElement) * numElements);
	
	/* Vectors offset */
	vectorOffset = totalSize;
	totalSize += MAXALIGN((VARHDRSZ + sizeof(float) * dimensions + 16) * numElements);
	
	/* HeapTIDs offset */
	heaptidsOffset = totalSize;
	totalSize += MAXALIGN(sizeof(ItemPointerData) * HNSW_HEAPTIDS * numElements);
	
	/* Neighbors offset - estimate generously */
	neighborsOffset = totalSize;
	totalSize += MAXALIGN((sizeof(HnswShmNeighbors) + sizeof(uint32) * m * 2) * numElements * HNSW_SHM_MAX_LEVEL);
	
	elog(LOG, "HnswShm: [PID %d] Allocating %zu bytes of shared memory", 
		 MyProcPid, totalSize);
	
	/* Create DSM segment */
	segment = dsm_create(totalSize, 0);
	if (segment == NULL)
	{
		MemoryContextSwitchTo(oldCtx);
		MemoryContextDelete(loadCtx);
		elog(WARNING, "HnswShm: [PID %d] Failed to create DSM segment of size %zu", 
			 MyProcPid, totalSize);
		return NULL;
	}
	
	elog(LOG, "HnswShm: [PID %d] Created DSM segment, handle=%u", 
		 MyProcPid, dsm_segment_handle(segment));
	
	/* Initialize graph header */
	graph = (HnswShmGraph *) dsm_segment_address(segment);
	memset(graph, 0, sizeof(HnswShmGraph));
	
	graph->magic = HNSW_SHM_MAGIC;
	graph->version = HNSW_SHM_VERSION;
	graph->indexOid = RelationGetRelid(index);
	graph->numElements = numElements;
	graph->m = m;
	graph->dimensions = dimensions;
	graph->totalSize = totalSize;
	graph->elementsOffset = currentOffset;
	graph->vectorsOffset = vectorOffset;
	graph->heaptidsOffset = heaptidsOffset;
	graph->neighborsOffset = neighborsOffset;
	graph->valid = false;  /* Set to true after loading completes */
	graph->loadedTuples = numElements;
	
	SpinLockInit(&graph->lock);
	pg_atomic_init_u32(&graph->refcount, 1);
	
	elements = (HnswShmElement *) HnswShmGetPtr(graph, graph->elementsOffset);
	memset(elements, 0, sizeof(HnswShmElement) * numElements);
	
	/* Single pass: Load elements AND their neighbors together */
	nblocks = RelationGetNumberOfBlocks(index);
	idx = 0;
	
	vecOff = vectorOffset;
	tidOff = heaptidsOffset;
	nbrOff = neighborsOffset;
	
	for (blkno = HNSW_HEAD_BLKNO; blkno < nblocks; blkno++)
	{
		Buffer		buf;
		Page		page;
		OffsetNumber maxoff;
		
		buf = ReadBuffer(index, blkno);
		LockBuffer(buf, BUFFER_LOCK_SHARE);
		page = BufferGetPage(buf);
		maxoff = PageGetMaxOffsetNumber(page);
		
		for (OffsetNumber off = FirstOffsetNumber; off <= maxoff; off++)
		{
			ItemId		itemid = PageGetItemId(page, off);
			HnswElementTuple etup;
			
			if (!ItemIdIsUsed(itemid))
				continue;
			
			etup = (HnswElementTuple) PageGetItem(page, itemid);
			
			if (HnswIsElementTuple(etup))
			{
				HnswShmElement *shmElem = &elements[idx];
				Vector	   *vec;
				Size		vecSize;
				int			i;
				ItemPointerData *tids;
				BlockNumber neighborPage;
				OffsetNumber neighborOffno;
				
				/* Copy basic info */
				shmElem->hash = etup->version;  /* Use version as pseudo-hash */
				shmElem->level = etup->level;
				shmElem->deleted = etup->deleted;
				shmElem->blkno = blkno;
				shmElem->offno = off;
				
				/* Track max level */
				if (etup->level > graph->maxLevel)
					graph->maxLevel = etup->level;
				
				/* Copy vector - NOTE: data is flexible array member, use &etup->data */
				vec = (Vector *) &etup->data;
				vecSize = VARSIZE(vec);
				
				/* DIAGNOSTIC Step 1: Verify source vector from disk */
				if (idx < 3)
				{
					elog(LOG, "DIAG WRITE idx=%d: Source vec ptr=%p, VARSIZE=%zu, dim=%d",
						 idx, (void*)vec, vecSize, vec->dim);
					elog(LOG, "DIAG WRITE idx=%d: Source x[0]=%.6f, x[1]=%.6f, x[2]=%.6f",
						 idx, vec->x[0], vec->x[1], vec->x[2]);
				}
				
				/* DIAGNOSTIC Step 2: Verify target address */
				if (idx < 3)
				{
					elog(LOG, "DIAG WRITE idx=%d: Target vecOff=%zu, graph=%p, dest=%p, totalSize=%zu",
						 idx, (Size)vecOff, (void*)graph, (void*)((char *)graph + vecOff), graph->totalSize);
				}
				
				shmElem->vectorOffset = vecOff;
				memcpy((char *)graph + vecOff, vec, vecSize);
				
				/* DIAGNOSTIC Step 3: Verify immediately after write */
				if (idx < 3)
				{
					Vector *verifyVec = (Vector *)((char *)graph + vecOff);
					elog(LOG, "DIAG WRITE idx=%d: After memcpy verify: dim=%d, x[0]=%.6f, x[1]=%.6f",
						 idx, verifyVec->dim, verifyVec->x[0], verifyVec->x[1]);
				}
				
				vecOff += MAXALIGN(vecSize);
				
				/* Copy HeapTIDs */
				shmElem->heaptidsLength = 0;
				shmElem->heaptidsOffset = tidOff;
				tids = (ItemPointerData *) ((char *)graph + tidOff);
				for (i = 0; i < HNSW_HEAPTIDS; i++)
				{
					if (ItemPointerIsValid(&etup->heaptids[i]))
					{
						tids[shmElem->heaptidsLength++] = etup->heaptids[i];
					}
					else
						break;
				}
				tidOff += MAXALIGN(sizeof(ItemPointerData) * HNSW_HEAPTIDS);
				
				/* Initialize neighbor offsets to 0 */
				for (i = 0; i <= shmElem->level && i < HNSW_SHM_MAX_LEVEL; i++)
				{
					shmElem->neighborOffsets[i] = 0;
				}
				
				/* 
				 * KEY FIX: Use neighbortid to find the correct neighbor tuple
				 * Each element has a neighbortid field pointing to its neighbor tuple
				 */
				neighborPage = ItemPointerGetBlockNumber(&etup->neighbortid);
				neighborOffno = ItemPointerGetOffsetNumber(&etup->neighbortid);
				
				if (BlockNumberIsValid(neighborPage) && OffsetNumberIsValid(neighborOffno))
				{
					Buffer		nbrBuf = InvalidBuffer;
					Page		nbrPage;
					HnswNeighborTuple ntup;
					ItemId		nbrItemId;
					
					/* Read neighbor page (may be same as current page) */
					if (neighborPage == blkno)
					{
						/* Same page, reuse current buffer */
						nbrPage = page;
					}
					else
					{
						/* Different page, read it */
						nbrBuf = ReadBuffer(index, neighborPage);
						LockBuffer(nbrBuf, BUFFER_LOCK_SHARE);
						nbrPage = BufferGetPage(nbrBuf);
					}
					
					nbrItemId = PageGetItemId(nbrPage, neighborOffno);
					if (ItemIdIsUsed(nbrItemId))
					{
						ntup = (HnswNeighborTuple) PageGetItem(nbrPage, nbrItemId);
						
						if (HnswIsNeighborTuple(ntup))
						{
							int lc;
							
							/* Load neighbors for each level */
							for (lc = shmElem->level; lc >= 0; lc--)
							{
								int lm = HnswGetLayerM(m, lc);
								int start = (shmElem->level - lc) * m;
								HnswShmNeighbors *shmNbrs;
								int count = 0;
								
								shmElem->neighborOffsets[lc] = nbrOff;
								shmNbrs = (HnswShmNeighbors *) ((char *)graph + nbrOff);
								nbrOff += MAXALIGN(sizeof(HnswShmNeighbors) + sizeof(uint32) * lm);
								
								for (i = 0; i < lm; i++)
								{
									ItemPointerData *indextid = &ntup->indextids[start + i];
									bool found;
									TidIdxEntry *entry;
									
									if (!ItemPointerIsValid(indextid))
										break;
									
									/* Lookup element index */
									entry = hash_search(tidToIdx, indextid, HASH_FIND, &found);
									if (found)
									{
										shmNbrs->indices[count++] = entry->idx;
									}
								}
								shmNbrs->count = count;
							}
							
							/* DEBUG: Log first few elements with full details */
							if (idx < 5)
							{
								HnswShmNeighbors *nbrs0 = (HnswShmNeighbors *) ((char *)graph + shmElem->neighborOffsets[0]);
								ItemPointerData *htids = (ItemPointerData *) ((char *)graph + shmElem->heaptidsOffset);
								elog(LOG, "HnswShm Load DETAIL: idx=%d, elemPos=(%u,%u), neighborPos=(%u,%u), level=%d",
									 idx, blkno, off, neighborPage, neighborOffno, shmElem->level);
								elog(LOG, "HnswShm Load DETAIL: idx=%d, heaptidsLength=%d, heaptidsOffset=%u",
									 idx, shmElem->heaptidsLength, shmElem->heaptidsOffset);
								if (shmElem->heaptidsLength > 0)
								{
									elog(LOG, "HnswShm Load DETAIL: idx=%d, heaptid[0]=(%u,%u)",
										 idx, ItemPointerGetBlockNumber(&htids[0]), ItemPointerGetOffsetNumber(&htids[0]));
								}
								elog(LOG, "HnswShm Load DETAIL: idx=%d, L0_neighbors=%d, first3_nbrs=[%d,%d,%d]",
									 idx, nbrs0->count,
									 nbrs0->count > 0 ? nbrs0->indices[0] : -1,
									 nbrs0->count > 1 ? nbrs0->indices[1] : -1,
									 nbrs0->count > 2 ? nbrs0->indices[2] : -1);
							}
						}
					}
					
					/* Release neighbor buffer if we read a different page */
					if (BufferIsValid(nbrBuf))
						UnlockReleaseBuffer(nbrBuf);
				}
				
				idx++;
			}
		}
		
		UnlockReleaseBuffer(buf);
	}
	
	/* Find entry point */
	metaBuf = ReadBuffer(index, HNSW_METAPAGE_BLKNO);
	LockBuffer(metaBuf, BUFFER_LOCK_SHARE);
	metaPage = BufferGetPage(metaBuf);
	metap = HnswPageGetMeta(metaPage);
	
	if (BlockNumberIsValid(metap->entryBlkno))
	{
		ItemPointerData entryTid;
		bool found;
		TidIdxEntry *entry;
		
		ItemPointerSet(&entryTid, metap->entryBlkno, metap->entryOffno);
		entry = hash_search(tidToIdx, &entryTid, HASH_FIND, &found);
		if (found)
		{
			graph->entryPointIdx = entry->idx;
		}
		else
		{
			graph->entryPointIdx = 0;
		}
	}
	else
	{
		graph->entryPointIdx = -1;
	}
	
	UnlockReleaseBuffer(metaBuf);
	
	/* DIAGNOSTIC Step 4: Verify loaded data before marking valid */
	{
		int testIndices[] = {0, 1, 2, graph->entryPointIdx};
		int t;
		for (t = 0; t < 4; t++)
		{
			int testIdx = testIndices[t];
			HnswShmElement *testElem;
			Vector *testVec;
			
			if (testIdx < 0 || testIdx >= (int)numElements)
				continue;
			
			testElem = HnswShmGetElement(graph, testIdx);
			testVec = (Vector *) HnswShmGetPtr(graph, testElem->vectorOffset);
			
			elog(LOG, "DIAG FINAL VERIFY idx=%d: vectorOffset=%u, dim=%d, x[0]=%.6f, x[1]=%.6f",
				 testIdx, testElem->vectorOffset, testVec->dim, testVec->x[0], testVec->x[1]);
		}
	}
	
	/* Mark as valid */
	graph->valid = true;
	
	/* Keep segment pinned and write handle to metadata for other backends */
	dsm_pin_segment(segment);
	WriteDsmHandleToMeta(index, dsm_segment_handle(segment));
	
	/* Cache the handle */
	shmHandle.indexOid = RelationGetRelid(index);
	shmHandle.segment = segment;
	shmHandle.graph = graph;
	shmHandle.attached = true;
	shmHandleInitialized = true;
	
	MemoryContextSwitchTo(oldCtx);
	MemoryContextDelete(loadCtx);
	
	elog(LOG, "HnswShm: [PID %d] Successfully loaded %d elements, entry point at index %d, DSM handle=%u",
		 MyProcPid, numElements, graph->entryPointIdx, dsm_segment_handle(segment));
	
	return graph;
}

/*
 * Get shared memory graph for index (with caching)
 */
HnswShmGraph *
HnswShmGet(Relation index)
{
	Oid indexOid = RelationGetRelid(index);
	dsm_handle storedHandle;
	dsm_segment *segment;
	HnswShmGraph *graph;
	
	/* Check if shared memory is enabled */
	if (!HnswShmEnabled(index))
		return NULL;
	
	/* 
	 * Validate cache - check if we have a valid cached handle for this index
	 */
	if (shmHandleInitialized && shmHandle.attached && shmHandle.indexOid == indexOid)
	{
		if (ValidateDsmSegment(shmHandle.segment, shmHandle.graph))
		{
			elog(LOG, "HnswShm: [PID %d] Using cached DSM for index %u", 
				 MyProcPid, indexOid);
			return shmHandle.graph;
		}
		else
		{
			elog(LOG, "HnswShm: [PID %d] Cached DSM is invalid, reloading", MyProcPid);
			ResetShmHandle();
		}
	}
	
	/* 
	 * Try to attach to existing DSM segment from metadata
	 * This allows multiple backends to share the same segment
	 */
	storedHandle = ReadDsmHandleFromMeta(index);
	
	if (storedHandle != 0)
	{
		elog(LOG, "HnswShm: [PID %d] Attempting to attach to existing DSM handle %u for index %u",
			 MyProcPid, storedHandle, indexOid);
		
		PG_TRY();
		{
			segment = dsm_attach(storedHandle);
			
			if (segment != NULL)
			{
				graph = (HnswShmGraph *) dsm_segment_address(segment);
				
				if (ValidateDsmSegment(segment, graph))
				{
					/* Successfully attached to existing segment */
					dsm_pin_mapping(segment);
					
					shmHandle.indexOid = indexOid;
					shmHandle.segment = segment;
					shmHandle.graph = graph;
					shmHandle.attached = true;
					shmHandleInitialized = true;
					
					elog(LOG, "HnswShm: [PID %d] Successfully attached to DSM, %d elements loaded",
						 MyProcPid, graph->numElements);
					
					return graph;
				}
				else
				{
					elog(LOG, "HnswShm: [PID %d] Attached DSM is invalid, will create new",
						 MyProcPid);
					dsm_detach(segment);
				}
			}
		}
		PG_CATCH();
		{
			/* Attachment failed, will create new segment */
			elog(LOG, "HnswShm: [PID %d] Failed to attach to DSM handle %u, will create new",
				 MyProcPid, storedHandle);
			FlushErrorState();
		}
		PG_END_TRY();
	}
	
	/* No existing valid segment - create new one */
	elog(LOG, "HnswShm: [PID %d] No valid existing DSM, creating new for index %u",
		 MyProcPid, indexOid);
	return HnswShmLoad(index);
}

/*
 * Check if shared memory graph is available
 */
bool
HnswShmIsAvailable(Relation index)
{
	if (!HnswShmEnabled(index))
		return false;
	
	/* Only trust cache if initialized in this backend */
	if (!shmHandleInitialized)
		return false;
	
	if (shmHandle.attached && 
		shmHandle.indexOid == RelationGetRelid(index) &&
		shmHandle.segment != NULL &&
		shmHandle.graph != NULL &&
		shmHandle.graph->magic == HNSW_SHM_MAGIC &&
		shmHandle.graph->valid)
		return true;
	
	return false;
}

/*
 * Invalidate shared memory graph
 */
void
HnswShmInvalidate(Oid indexOid)
{
	elog(LOG, "HnswShm: [PID %d] Invalidating DSM for index %u",
		 MyProcPid, indexOid);
	
	if (!shmHandleInitialized)
		return;
	
	if (shmHandle.attached && shmHandle.indexOid == indexOid)
	{
		if (shmHandle.graph != NULL && shmHandle.segment != NULL)
		{
			SpinLockAcquire(&shmHandle.graph->lock);
			shmHandle.graph->valid = false;
			SpinLockRelease(&shmHandle.graph->lock);
			
			elog(LOG, "HnswShm: [PID %d] Marked DSM as invalid", MyProcPid);
		}
		
		if (shmHandle.segment)
		{
			dsm_detach(shmHandle.segment);
		}
		
		ResetShmHandle();
	}
}

/*
 * Unload shared memory graph
 */
void
HnswShmUnload(Oid indexOid)
{
	HnswShmInvalidate(indexOid);
}

/*
 * Get entry point candidate from shared memory
 */
HnswSearchCandidate *
HnswShmGetEntryCandidate(HnswShmGraph *graph, HnswQuery *q,
						 Relation index, HnswSupport *support)
{
	HnswSearchCandidate *sc;
	HnswShmElement *entryElem;
	Datum		entryVec;
	Vector	   *vec;
	
	if (graph->entryPointIdx < 0)
		return NULL;
	
	entryElem = HnswShmGetElement(graph, graph->entryPointIdx);
	if (entryElem == NULL || entryElem->deleted)
		return NULL;
	
	entryVec = HnswShmGetVector(graph, entryElem);
	
	/* DEBUG: Verify vector data in detail */
	{
		char *basePtr = (char *)graph;
		char *vecPtr = basePtr + entryElem->vectorOffset;
		uint32 rawHeader = *((uint32 *)vecPtr);
		
		vec = DatumGetVector(entryVec);
		elog(LOG, "DIAG ENTRY: graph=%p, vectorOffset=%u, vecPtr=%p", 
			 (void*)graph, entryElem->vectorOffset, (void*)vecPtr);
		elog(LOG, "DIAG ENTRY: rawHeader=0x%08x (VARSIZE=%u), dim=%d", 
			 rawHeader, (unsigned int)VARSIZE(vec), vec->dim);
		elog(LOG, "DIAG ENTRY: x[0]=%.6f, x[1]=%.6f, x[2]=%.6f, x[127]=%.6f",
			 vec->x[0], vec->x[1], vec->x[2], vec->x[127]);
	}
	
	/* Calculate distance using HnswGetDistance to handle SQ8 vectors */
	sc = palloc(sizeof(HnswSearchCandidate));
	sc->distance = HnswGetDistance(q->value, entryVec, support);
	
	/* Store element index in the element pointer union */
	/* We abuse the pointer field to store the index for shm mode */
	sc->element.relptr.relptr_off = graph->entryPointIdx + 1;  /* +1 to avoid 0 */
	
	elog(LOG, "HnswShm EntryCandidate: distance=%.4f", sc->distance);
	
	return sc;
}

/*
 * Helper: Add to visited set (using element index as key)
 */
static void
ShmAddToVisited(visited_hash *v, int elemIdx, uint32 hash, bool *found)
{
	/* Use offset hash with element index as key */
	offsethash_insert_hash(v->offsets, (Size)elemIdx, hash, found);
}

/*
 * Search layer in shared memory graph
 */
List *
HnswShmSearchLayer(HnswShmGraph *graph, HnswQuery *q, 
				   List *ep, int ef, int lc, 
				   Relation index, HnswSupport *support, 
				   int m, visited_hash *v, 
				   pairingheap **discarded, 
				   bool initVisited, int64 *tuples,
				   int patience)
{
	List	   *w = NIL;
	pairingheap *C;
	pairingheap *W;
	int			wlen = 0;
	visited_hash vh;
	ListCell   *lc2;
	int			patience_limit = patience > 0 ? patience : HNSW_SEARCH_PATIENCE;
	int			steps_without_improvement = 0;
	
	if (v == NULL)
	{
		v = &vh;
		initVisited = true;
	}
	
	if (initVisited)
	{
		/* Initialize visited hash using offset hash (element indices) */
		v->offsets = offsethash_create(CurrentMemoryContext, 
									   Min(ef * m * 2, graph->numElements),
									   NULL);
		
		if (discarded != NULL)
			*discarded = pairingheap_allocate(ShmCompareNearestCandidates, NULL);
	}
	
	C = pairingheap_allocate(ShmCompareNearestCandidates, NULL);
	W = pairingheap_allocate(ShmCompareFurthestCandidates, NULL);
	
	/* Add entry points */
	foreach(lc2, ep)
	{
		HnswSearchCandidate *sc = (HnswSearchCandidate *) lfirst(lc2);
		bool found;
		int elemIdx = sc->element.relptr.relptr_off - 1;
		HnswShmElement *elem = HnswShmGetElement(graph, elemIdx);
		
		if (initVisited && elem)
		{
			ShmAddToVisited(v, elemIdx, elem->hash, &found);
			
			if (tuples != NULL)
				(*tuples)++;
		}
		
		pairingheap_add(C, &sc->c_node);
		pairingheap_add(W, &sc->w_node);
		
		if (elem && elem->heaptidsLength > 0)
			wlen++;
	}
	
	while (!pairingheap_is_empty(C))
	{
		HnswSearchCandidate *c = HnswGetSearchCandidate(c_node, pairingheap_remove_first(C));
		HnswSearchCandidate *f = HnswGetSearchCandidate(w_node, pairingheap_first(W));
		int			cIdx = c->element.relptr.relptr_off - 1;
		HnswShmElement *cElem;
		HnswShmNeighbors *neighbors;
		bool		improved = false;
		int			i;
		
		if (c->distance > f->distance)
		{
			/* Early termination with patience */
			steps_without_improvement++;
			if (steps_without_improvement >= patience_limit)
				break;
			continue;
		}
		
		cElem = HnswShmGetElement(graph, cIdx);
		if (cElem == NULL)
			continue;
		
		neighbors = HnswShmGetNeighbors(graph, cElem, lc);
		if (neighbors == NULL)
			continue;
		
		/* Process neighbors */
		for (i = 0; i < neighbors->count; i++)
		{
			int neighborIdx = neighbors->indices[i];
			HnswShmElement *neighborElem;
			bool found;
			Datum neighborVec;
			double distance;
			HnswSearchCandidate *sc;
			
			neighborElem = HnswShmGetElement(graph, neighborIdx);
			if (neighborElem == NULL)
				continue;
			
			/* Check if visited */
			ShmAddToVisited(v, neighborIdx, neighborElem->hash, &found);
			if (found)
				continue;
			
			if (tuples != NULL)
				(*tuples)++;
			
			/* Compute distance using HnswGetDistance to handle SQ8 vectors */
			neighborVec = HnswShmGetVector(graph, neighborElem);
			distance = HnswGetDistance(q->value, neighborVec, support);
			
			f = HnswGetSearchCandidate(w_node, pairingheap_first(W));
			
			if (distance < f->distance || wlen < ef)
			{
				sc = palloc(sizeof(HnswSearchCandidate));
				sc->element.relptr.relptr_off = neighborIdx + 1;
				sc->distance = distance;
				
				pairingheap_add(C, &sc->c_node);
				pairingheap_add(W, &sc->w_node);
				
				if (neighborElem->heaptidsLength > 0)
					wlen++;
				
				if (wlen > ef)
				{
					HnswSearchCandidate *removed = HnswGetSearchCandidate(w_node, pairingheap_remove_first(W));
					HnswShmElement *removedElem = HnswShmGetElement(graph, removed->element.relptr.relptr_off - 1);
					
					if (removedElem && removedElem->heaptidsLength > 0)
						wlen--;
					
					if (discarded != NULL)
						pairingheap_add(*discarded, &removed->w_node);
				}
				
				improved = true;
			}
			else if (discarded != NULL)
			{
				/* Add to discarded for iterative scan */
				sc = palloc(sizeof(HnswSearchCandidate));
				sc->element.relptr.relptr_off = neighborIdx + 1;
				sc->distance = distance;
				pairingheap_add(*discarded, &sc->w_node);
			}
		}
		
		if (improved)
			steps_without_improvement = 0;
	}
	
	/* Collect results from W */
	while (!pairingheap_is_empty(W))
	{
		HnswSearchCandidate *sc = HnswGetSearchCandidate(w_node, pairingheap_remove_first(W));
		int elemIdx = sc->element.relptr.relptr_off - 1;
		HnswShmElement *elem = HnswShmGetElement(graph, elemIdx);
		
		/* Convert to disk-based element for result processing */
		if (elem && elem->heaptidsLength > 0)
		{
			/* Create a temporary element for the result */
			HnswSearchCandidate *result = palloc(sizeof(HnswSearchCandidate));
			result->distance = sc->distance;
			/* Store block/offset for result retrieval */
			result->element.relptr.relptr_off = elemIdx + 1;
			
			w = lcons(result, w);
		}
	}
	
	return w;
}
