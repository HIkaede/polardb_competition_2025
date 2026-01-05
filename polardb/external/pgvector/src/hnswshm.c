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
#include "utils/hsearch.h"
#include "utils/memutils.h"
#include "utils/rel.h"
#include "common/hashfn.h"

#include "hnsw.h"
#include "hnswshm.h"
#include "vector.h"
#include "sq8utils.h"

#if PG_VERSION_NUM < 170000
static inline uint64
murmurhash64(uint64 data)
{
	uint64		h = data;

	h ^= h >> 33;
	h *= 0xff51afd7ed558ccd;
	h ^= h >> 33;
	h *= 0xc4ceb9fe1a85ec53;
	h ^= h >> 33;

	return h;
}
#endif

/*
 * Hash function for element index (matches hnswutils.c hash_offset)
 */
static uint32
shm_hash_idx(Size idx)
{
#if SIZEOF_SIZE_T == 8
	return murmurhash64((uint64) idx);
#else
	return murmurhash32((uint32) idx);
#endif
}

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

/* Per-element size summary collected while building the TID map */
typedef struct HnswShmSizeStats
{
	Size		vectorsSize;    /* total aligned vector payload */
	Size		neighborsSize;  /* total aligned neighbor arrays */
	int			maxLevel;       /* observed max level */
} HnswShmSizeStats;

/* Forward declaration for sizing helpers */
static HTAB *BuildTidToIdxMap(Relation index, int m, int *numElements, HnswShmSizeStats *stats);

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
	Size		size;
	MemoryContext estCtx;
	MemoryContext oldCtx;
	HnswShmSizeStats stats;
	HTAB	   *tidToIdx;
	int			numElements;
	
	/* Read metadata */
	buf = ReadBuffer(index, HNSW_METAPAGE_BLKNO);
	LockBuffer(buf, BUFFER_LOCK_SHARE);
	page = BufferGetPage(buf);
	metap = HnswPageGetMeta(page);
	
	m = metap->m;
	
	UnlockReleaseBuffer(buf);

	/* Use the same sizing pass as load to avoid overestimation */
	estCtx = AllocSetContextCreate(CurrentMemoryContext,
								 "HnswShmEstimate",
								 ALLOCSET_SMALL_SIZES);
	oldCtx = MemoryContextSwitchTo(estCtx);

	memset(&stats, 0, sizeof(stats));
	tidToIdx = BuildTidToIdxMap(index, m, &numElements, &stats);

	/* Header */
	size = MAXALIGN(sizeof(HnswShmGraph));

	/* Elements array */
	size += MAXALIGN(sizeof(HnswShmElement) * numElements);

	/* Vectors and HeapTIDs */
	size += stats.vectorsSize;
	size = MAXALIGN(size);
	size += MAXALIGN(sizeof(ItemPointerData) * HNSW_HEAPTIDS) * numElements;

	/* Neighbors */
	size = MAXALIGN(size);
	size += stats.neighborsSize;
	size = MAXALIGN(size);

	if (tidToIdx)
		hash_destroy(tidToIdx);

	MemoryContextSwitchTo(oldCtx);
	MemoryContextDelete(estCtx);

	return size;
}

/*
 * Build TID to index mapping by scanning all element pages
 */
static HTAB *
BuildTidToIdxMap(Relation index, int m, int *numElements, HnswShmSizeStats *stats)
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
				bool		found;
				int			lc;
				int			cappedLevel;
				
				ItemPointerSet(&tid, blkno, off);
				entry = hash_search(tidToIdx, &tid, HASH_ENTER, &found);
				entry->idx = idx++;

				/* Collect per-element size information in the same pass */
				if (stats)
				{
					Size	vecSize;
					void   *vec = (void *) &etup->data;
					
					vecSize = VARSIZE(vec);
					stats->vectorsSize += MAXALIGN(vecSize);
					
					cappedLevel = Min((int) etup->level, HNSW_SHM_MAX_LEVEL - 1);
					stats->maxLevel = Max(stats->maxLevel, cappedLevel);
					for (lc = cappedLevel; lc >= 0; lc--)
					{
						int lm = HnswGetLayerM(m, lc);
						stats->neighborsSize += MAXALIGN(sizeof(HnswShmNeighbors) + sizeof(uint32) * lm);
					}
				}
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
	HnswShmSizeStats stats;

	memset(&stats, 0, sizeof(stats));
	tidToIdx = BuildTidToIdxMap(index, m, &numElements, &stats);
	
	if (numElements == 0)
	{
		MemoryContextSwitchTo(oldCtx);
		MemoryContextDelete(loadCtx);

		return NULL;
	}
	
	/* Calculate total size needed using collected stats */
	totalSize = MAXALIGN(sizeof(HnswShmGraph));

	/* Elements offset */
	currentOffset = totalSize;
	totalSize += MAXALIGN(sizeof(HnswShmElement) * numElements);

	/* Vectors offset (actual payload sizes) */
	vectorOffset = totalSize;
	totalSize += stats.vectorsSize;

	/* HeapTIDs offset */
	totalSize = MAXALIGN(totalSize);
	heaptidsOffset = totalSize;
	totalSize += MAXALIGN(sizeof(ItemPointerData) * HNSW_HEAPTIDS) * numElements;

	/* Neighbors offset (per-element levels only) */
	totalSize = MAXALIGN(totalSize);
	neighborsOffset = totalSize;
	totalSize += stats.neighborsSize;

	totalSize = MAXALIGN(totalSize);
	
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

	/* Initialize graph header */
	graph = (HnswShmGraph *) dsm_segment_address(segment);
	memset(graph, 0, sizeof(HnswShmGraph));
	
	graph->magic = HNSW_SHM_MAGIC;
	graph->version = HNSW_SHM_VERSION;
	graph->indexOid = RelationGetRelid(index);
	graph->numElements = numElements;
	graph->m = m;
	graph->dimensions = dimensions;
	graph->maxLevel = stats.maxLevel;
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
				void	   *vec;  /* Could be Vector or VectorSQ8 depending on unused field */
				Size		vecSize;
				int			i;
				ItemPointerData *tids;
				BlockNumber neighborPage;
				OffsetNumber neighborOffno;
				int			elementLevel = etup->level;
				int			cappedLevel = Min(elementLevel, HNSW_SHM_MAX_LEVEL - 1);
				
				/* Copy basic info */
				shmElem->hash = shm_hash_idx((Size)idx);  /* Use proper hash of element index */
				shmElem->level = cappedLevel;
				shmElem->deleted = etup->deleted;
				shmElem->blkno = blkno;
				shmElem->offno = off;
				
				/* Track max level */
				if (cappedLevel > graph->maxLevel)
					graph->maxLevel = cappedLevel;
				
				/* 
				 * Copy vector data - works for both Vector and VectorSQ8
				 * The unused field in the vector header indicates the type:
				 * - unused=0: regular Vector (float array)
				 * - unused=1: VectorSQ8 (quantized uint8 array)
				 * Both use VARSIZE for correct size determination.
				 */
				vec = (void *) &etup->data;
				vecSize = VARSIZE(vec);
				
				shmElem->vectorOffset = vecOff;
				memcpy((char *)graph + vecOff, vec, vecSize);
				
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
				for (i = 0; i <= cappedLevel; i++)
					shmElem->neighborOffsets[i] = 0;
				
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
							for (lc = cappedLevel; lc >= 0; lc--)
							{
								int lm = HnswGetLayerM(m, lc);
								int start = (elementLevel - lc) * m;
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
			return shmHandle.graph;
		}
		else
		{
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
					
					return graph;
				}
				else
				{
					dsm_detach(segment);
				}
			}
		}
		PG_CATCH();
		{
			/* Attachment failed, will create new segment */
			FlushErrorState();
		}
		PG_END_TRY();
	}
	
	/* No existing valid segment - create new one */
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
	
	if (!shmHandleInitialized)
		return;
	
	if (shmHandle.attached && shmHandle.indexOid == indexOid)
	{
		if (shmHandle.graph != NULL && shmHandle.segment != NULL)
		{
			SpinLockAcquire(&shmHandle.graph->lock);
			shmHandle.graph->valid = false;
			SpinLockRelease(&shmHandle.graph->lock);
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
	
	if (graph->entryPointIdx < 0)
		return NULL;
	
	entryElem = HnswShmGetElement(graph, graph->entryPointIdx);
	if (entryElem == NULL || entryElem->deleted)
		return NULL;
	
	entryVec = HnswShmGetVector(graph, entryElem);

	/* Calculate distance using HnswGetDistance to handle SQ8 vectors */
	sc = palloc(sizeof(HnswSearchCandidate));
	sc->distance = HnswGetDistance(q->value, entryVec, support);
	
	/* Store element index in the element pointer union */
	/* We abuse the pointer field to store the index for shm mode */
	sc->element.relptr.relptr_off = graph->entryPointIdx + 1;  /* +1 to avoid 0 */
	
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

	/* Add entry points with aggressive prefetching */
	foreach(lc2, ep)
	{
		HnswSearchCandidate *sc = (HnswSearchCandidate *) lfirst(lc2);
		bool found;
		int elemIdx = sc->element.relptr.relptr_off - 1;
		HnswShmElement *elem = HnswShmGetElement(graph, elemIdx);

		/* Prefetch next 2 entry points if available */
		for (int p = 1; p <= 2; p++)
		{
			ListCell *nextCell = lnext(ep, lc2);
			for (int skip = 1; skip < p && nextCell != NULL; skip++)
				nextCell = lnext(ep, nextCell);

			if (nextCell != NULL)
			{
				HnswSearchCandidate *nextSc = (HnswSearchCandidate *) lfirst(nextCell);
				int nextElemIdx = nextSc->element.relptr.relptr_off - 1;
				HnswShmElement *nextElem = HnswShmGetElement(graph, nextElemIdx);
				if (nextElem)
				{
					__builtin_prefetch(nextElem, 0, 3);
				}
			}
		}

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
	
	/* Prefetch first W element for early access */
	if (!pairingheap_is_empty(W))
	{
		HnswSearchCandidate *firstW = HnswGetSearchCandidate(w_node, pairingheap_first(W));
		__builtin_prefetch(firstW, 0, 3);

		/* Also prefetch the element data for the first W entry */
		int firstWElemIdx = firstW->element.relptr.relptr_off - 1;
		HnswShmElement *firstWElem = HnswShmGetElement(graph, firstWElemIdx);
		if (firstWElem)
		{
			__builtin_prefetch(firstWElem, 0, 3);
		}
	}

	while (!pairingheap_is_empty(C))
	{
		HnswSearchCandidate *c = HnswGetSearchCandidate(c_node, pairingheap_remove_first(C));

		/* Prefetch W's first element before accessing it */
		HnswSearchCandidate *f = NULL;
		if (!pairingheap_is_empty(W))
		{
			f = HnswGetSearchCandidate(w_node, pairingheap_first(W));
			__builtin_prefetch(f, 0, 3);
		}

		int			cIdx = c->element.relptr.relptr_off - 1;
		HnswShmElement *cElem;
		HnswShmNeighbors *neighbors;
		bool		result_updated = false;
		int			i;

		/* Standard HNSW termination: stop only when result set is already full */
		if (f && c->distance > f->distance && wlen >= ef)
			break;

		/* Patience-based early stopping: exit if stuck in local optimum */
		if (steps_without_improvement >= patience_limit)
			break;

		cElem = HnswShmGetElement(graph, cIdx);
		if (cElem == NULL)
			continue;

		/* Prefetch multiple upcoming candidates in C while processing current one */
		if (!pairingheap_is_empty(C))
		{
			/* Prefetch first candidate in C */
			HnswSearchCandidate *nextC = HnswGetSearchCandidate(c_node, pairingheap_first(C));
			int nextCIdx = nextC->element.relptr.relptr_off - 1;
			HnswShmElement *nextCElem = HnswShmGetElement(graph, nextCIdx);
			if (nextCElem)
			{
				__builtin_prefetch(nextCElem, 0, 3);
			}

			/* Prefetch second candidate if we had removed it temporarily */
			/* Note: We can't easily access more without modifying the heap,
			 * but the first prefetch is the most important */
		}

		neighbors = HnswShmGetNeighbors(graph, cElem, lc);
		if (neighbors == NULL)
			continue;

		/* Prefetch multiple first neighbors before the loop */
		if (neighbors->count > 0)
		{
			/* Prefetch first 3 neighbors' element structures */
			int prefetchCount = Min(3, neighbors->count);
			for (int p = 0; p < prefetchCount; p++)
			{
				int prefetchIdx = neighbors->indices[p];
				HnswShmElement *prefetchElem = HnswShmGetElement(graph, prefetchIdx);
				if (prefetchElem)
				{
					__builtin_prefetch(prefetchElem, 0, 3);
				}
			}
		}

		/* Process neighbors with aggressive prefetching */
		for (i = 0; i < neighbors->count; i++)
		{
			int neighborIdx = neighbors->indices[i];
			HnswShmElement *neighborElem;
			bool found;
			Datum neighborVec;
			double distance;
			HnswSearchCandidate *sc;
			bool alwaysAdd = wlen < ef;

			/* Aggressive prefetch: prefetch next 3 neighbors ahead */
			for (int p = 1; p <= 3; p++)
			{
				if (i + p < neighbors->count)
				{
					int nextIdx = neighbors->indices[i + p];
					HnswShmElement *nextElem = HnswShmGetElement(graph, nextIdx);
					if (nextElem)
					{
						/* Prefetch element structure with high locality */
						__builtin_prefetch(nextElem, 0, 3);

						/* Also prefetch the vector data for next neighbor */
						if (nextElem->vectorOffset > 0)
						{
							char *nextVec = (char *)graph + nextElem->vectorOffset;
							__builtin_prefetch(nextVec, 0, 3);
						}
					}
				}
			}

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

			/* Prefetch vector data for faster distance computation */
			__builtin_prefetch(DatumGetPointer(neighborVec), 0, 3);

			distance = HnswGetDistance(q->value, neighborVec, support);

			f = HnswGetSearchCandidate(w_node, pairingheap_first(W));
			
			if (distance < f->distance || alwaysAdd)
			{
				sc = palloc(sizeof(HnswSearchCandidate));
				sc->element.relptr.relptr_off = neighborIdx + 1;
				sc->distance = distance;

				pairingheap_add(C, &sc->c_node);
				pairingheap_add(W, &sc->w_node);
				result_updated = true;

				/* Prefetch newly added candidate for faster access */
				__builtin_prefetch(sc, 1, 0);
				
				if (neighborElem->heaptidsLength > 0)
				{
					wlen++;
					
					/* No need to decrement wlen */
					if (wlen > ef)
					{
						HnswSearchCandidate *removed = HnswGetSearchCandidate(w_node, pairingheap_remove_first(W));
						
						if (discarded != NULL)
							pairingheap_add(*discarded, &removed->w_node);
					}
				}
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
		
		/* Update patience based on whether result set was updated */
		if (result_updated)
			steps_without_improvement = 0;
		else
			steps_without_improvement++;
	}
	
	/* Collect results from W with aggressive prefetching */
	while (!pairingheap_is_empty(W))
	{
		HnswSearchCandidate *sc = HnswGetSearchCandidate(w_node, pairingheap_remove_first(W));
		int elemIdx = sc->element.relptr.relptr_off - 1;
		HnswShmElement *elem = HnswShmGetElement(graph, elemIdx);

		/* Prefetch multiple next elements from W while processing current one */
		int prefetchCount = 0;
		if (!pairingheap_is_empty(W))
		{
			HnswSearchCandidate *nextSc = HnswGetSearchCandidate(w_node, pairingheap_first(W));
			int nextElemIdx = nextSc->element.relptr.relptr_off - 1;
			HnswShmElement *nextElem = HnswShmGetElement(graph, nextElemIdx);
			if (nextElem)
			{
				__builtin_prefetch(nextElem, 0, 3);
				prefetchCount++;
			}
		}

		/* Try to prefetch second element (would need temp removal to access) */

		/* Convert to disk-based element for result processing */
		if (elem && elem->heaptidsLength > 0)
		{
			/* Create a temporary element for the result */
			HnswSearchCandidate *result = palloc(sizeof(HnswSearchCandidate));
			result->distance = sc->distance;
			/* Store block/offset for result retrieval */
			result->element.relptr.relptr_off = elemIdx + 1;

			w = lappend(w, result);
		}
	}
	
	return w;
}
