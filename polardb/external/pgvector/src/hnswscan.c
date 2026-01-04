#include "postgres.h"

#include "access/relscan.h"
#include "hnsw.h"
#include "hnswshm.h"
#include "pgstat.h"
#include "storage/bufmgr.h"
#include "storage/lmgr.h"
#include "utils/float.h"
#include "utils/hsearch.h"
#include "utils/memutils.h"

/*
 * Entry for tracking HeapTID usage per shared memory element
 * (used to avoid modifying shared memory during concurrent scans)
 */
typedef struct ShmElemUsageEntry
{
	int			elemIdx;		/* Element index (hash key) */
	int			usedCount;		/* Number of HeapTIDs already returned */
} ShmElemUsageEntry;

/*
 * Get scan items from shared memory graph (zero-IO path)
 */
static List *
GetScanItemsShm(IndexScanDesc scan, Datum value)
{
	HnswScanOpaque so = (HnswScanOpaque) scan->opaque;
	Relation	index = scan->indexRelation;
	HnswSupport *support = &so->support;
	HnswShmGraph *shmGraph;
	HnswSearchCandidate *entrySc;
	List	   *ep;
	List	   *w;
	HnswQuery  *q = &so->q;
	int			patience = HnswGetPatience(index);
	List	   *result;

	/* Get shared memory graph */
	shmGraph = HnswShmGet(index);
	if (shmGraph == NULL || !shmGraph->valid)
	{
		elog(LOG, "HnswShm Query: graph is NULL or invalid");
		return NIL;  /* Fall back to disk path */
	}

	q->value = value;
	so->m = shmGraph->m;

	if (shmGraph->entryPointIdx < 0)
	{
		elog(LOG, "HnswShm Query: entryPointIdx < 0");
		return NIL;
	}

	/* Get entry point candidate */
	entrySc = HnswShmGetEntryCandidate(shmGraph, q, index, support);
	if (entrySc == NULL)
	{
		elog(LOG, "HnswShm Query: entrySc is NULL");
		return NIL;
	}

	elog(LOG, "HnswShm Query: Starting search, entryPointIdx=%d, maxLevel=%d, m=%d, numElements=%d",
		 shmGraph->entryPointIdx, shmGraph->maxLevel, shmGraph->m, shmGraph->numElements);

	ep = list_make1(entrySc);

	/* Search upper layers */
	for (int lc = shmGraph->maxLevel; lc >= 1; lc--)
	{
		w = HnswShmSearchLayer(shmGraph, q, ep, 1, lc, index, support, 
							   shmGraph->m, NULL, NULL, true, NULL, patience);
		ep = w;
		if (list_length(ep) == 0)
		{
			elog(LOG, "HnswShm Query: upper layer %d returned empty", lc);
			break;
		}
	}

	/* Search layer 0 with ef_search */
	result = HnswShmSearchLayer(shmGraph, q, ep, hnsw_ef_search, 0, index, support,
							  shmGraph->m, &so->v, 
							  hnsw_iterative_scan != HNSW_ITERATIVE_SCAN_OFF ? &so->discarded : NULL,
							  true, &so->tuples, patience);
	
	elog(LOG, "HnswShm Query VERSION_FIX_V2: layer 0 returned %d candidates", list_length(result));
	
	/* DEBUG: Log first few candidates with their HeapTIDs */
	if (list_length(result) > 0)
	{
		ListCell *lc;
		int i = 0;
		foreach(lc, result)
		{
			if (i >= 5) break;
			HnswSearchCandidate *cand = (HnswSearchCandidate *) lfirst(lc);
			int candIdx = cand->element.relptr.relptr_off - 1;
			HnswShmElement *candElem = HnswShmGetElement(shmGraph, candIdx);
			if (candElem)
			{
				ItemPointerData *htids = HnswShmGetHeapTids(shmGraph, candElem);
				elog(LOG, "HnswShm Query CANDIDATE %d: elemIdx=%d, distance=%.4f, heaptidsLength=%d, heaptid[0]=(%u,%u)",
					 i, candIdx, cand->distance, candElem->heaptidsLength,
					 candElem->heaptidsLength > 0 ? ItemPointerGetBlockNumber(&htids[0]) : 0,
					 candElem->heaptidsLength > 0 ? ItemPointerGetOffsetNumber(&htids[0]) : 0);
			}
			i++;
		}
	}
	
	return result;
}

/*
 * Algorithm 5 from paper
 */
static List *
GetScanItems(IndexScanDesc scan, Datum value)
{
	HnswScanOpaque so = (HnswScanOpaque) scan->opaque;
	Relation	index = scan->indexRelation;
	HnswSupport *support = &so->support;
	List	   *ep;
	List	   *w;
	int			m;
	HnswElement entryPoint;
	char	   *base = NULL;
	HnswQuery  *q = &so->q;
	int			patience = HnswGetPatience(index);

	/* Get m and entry point */
	HnswGetMetaPageInfo(index, &m, &entryPoint);

	q->value = value;
	so->m = m;

	if (entryPoint == NULL)
		return NIL;

	ep = list_make1(HnswEntryCandidate(base, entryPoint, q, index, support, false));

	for (int lc = entryPoint->level; lc >= 1; lc--)
	{
		w = HnswSearchLayer(base, q, ep, 1, lc, index, support, m, false, NULL, NULL, NULL, true, NULL, patience);
		ep = w;
	}

	return HnswSearchLayer(base, q, ep, hnsw_ef_search, 0, index, support, m, false, NULL, &so->v, hnsw_iterative_scan != HNSW_ITERATIVE_SCAN_OFF ? &so->discarded : NULL, true, &so->tuples, patience);
}

/*
 * Resume scan at ground level with discarded candidates
 */
static List *
ResumeScanItems(IndexScanDesc scan)
{
	HnswScanOpaque so = (HnswScanOpaque) scan->opaque;
	Relation	index = scan->indexRelation;
	List	   *ep = NIL;
	char	   *base = NULL;
	int			batch_size = hnsw_ef_search;
	int			patience = HnswGetPatience(index);

	if (pairingheap_is_empty(so->discarded))
		return NIL;

	/* Get next batch of candidates */
	for (int i = 0; i < batch_size; i++)
	{
		HnswSearchCandidate *sc;

		if (pairingheap_is_empty(so->discarded))
			break;

		sc = HnswGetSearchCandidate(w_node, pairingheap_remove_first(so->discarded));

		ep = lappend(ep, sc);
	}

	return HnswSearchLayer(base, &so->q, ep, batch_size, 0, index, &so->support, so->m, false, NULL, &so->v, &so->discarded, false, &so->tuples, patience);
}

/*
 * Get scan value
 */
static Datum
GetScanValue(IndexScanDesc scan)
{
	HnswScanOpaque so = (HnswScanOpaque) scan->opaque;
	Datum		value;

	if (scan->orderByData->sk_flags & SK_ISNULL)
		value = PointerGetDatum(NULL);
	else
	{
		value = scan->orderByData->sk_argument;

		/* Value should not be compressed or toasted */
		Assert(!VARATT_IS_COMPRESSED(DatumGetPointer(value)));
		Assert(!VARATT_IS_EXTENDED(DatumGetPointer(value)));

		/* Normalize if needed */
		if (so->support.normprocinfo != NULL)
			value = HnswNormValue(so->typeInfo, so->support.collation, value);
	}

	return value;
}

#if defined(HNSW_MEMORY)
/*
 * Show memory usage
 */
static void
ShowMemoryUsage(HnswScanOpaque so)
{
	elog(INFO, "memory: %zu KB, tuples: " INT64_FORMAT, MemoryContextMemAllocated(so->tmpCtx, false) / 1024, so->tuples);
}
#endif

/*
 * Prepare for an index scan
 */
IndexScanDesc
hnswbeginscan(Relation index, int nkeys, int norderbys)
{
	IndexScanDesc scan;
	HnswScanOpaque so;
	double		maxMemory;

	scan = RelationGetIndexScan(index, nkeys, norderbys);

	so = (HnswScanOpaque) palloc(sizeof(HnswScanOpaqueData));
	so->typeInfo = HnswGetTypeInfo(index);
	so->shmElemUsage = NULL;  /* Initialize shared memory usage tracker */

	/* Set support functions */
	HnswInitSupport(&so->support, index);

	/*
	 * Use a lower max allocation size than default to allow scanning more
	 * tuples for iterative search before exceeding work_mem
	 */
	so->tmpCtx = AllocSetContextCreate(CurrentMemoryContext,
									   "Hnsw scan temporary context",
									   0, 8 * 1024, 256 * 1024);

	/* Calculate max memory */
	/* Add 256 extra bytes to fill last block when close */
	maxMemory = (double) work_mem * hnsw_scan_mem_multiplier * 1024.0 + 256;
	so->maxMemory = Min(maxMemory, (double) SIZE_MAX);

	scan->opaque = so;

	return scan;
}

/*
 * Start or restart an index scan
 */
void
hnswrescan(IndexScanDesc scan, ScanKey keys, int nkeys, ScanKey orderbys, int norderbys)
{
	HnswScanOpaque so = (HnswScanOpaque) scan->opaque;

	so->first = true;
	/* v and discarded are allocated in tmpCtx */
	so->v.tids = NULL;
	so->discarded = NULL;
	so->q_sq8 = NULL;		/* Reset cached quantized query vector */
	so->shmElemUsage = NULL;	/* Reset shared memory element usage tracker */
	so->tuples = 0;
	so->previousDistance = -get_float8_infinity();
	MemoryContextReset(so->tmpCtx);

	if (keys && scan->numberOfKeys > 0)
		memmove(scan->keyData, keys, scan->numberOfKeys * sizeof(ScanKeyData));

	if (orderbys && scan->numberOfOrderBys > 0)
		memmove(scan->orderByData, orderbys, scan->numberOfOrderBys * sizeof(ScanKeyData));
}

/*
 * Fetch the next tuple in the given scan
 */
bool
hnswgettuple(IndexScanDesc scan, ScanDirection dir)
{
	HnswScanOpaque so = (HnswScanOpaque) scan->opaque;
	MemoryContext oldCtx = MemoryContextSwitchTo(so->tmpCtx);

	/*
	 * Index can be used to scan backward, but Postgres doesn't support
	 * backward scan on operators
	 */
	Assert(ScanDirectionIsForward(dir));

	if (so->first)
	{
		Datum		value;

		/* Count index scan for stats */
		pgstat_count_index_scan(scan->indexRelation);
#if PG_VERSION_NUM >= 180000
		if (scan->instrument)
			scan->instrument->nsearches++;
#endif

		/* Safety check */
		if (scan->orderByData == NULL)
			elog(ERROR, "cannot scan hnsw index without order");

		/* Requires MVCC-compliant snapshot as not able to maintain a pin */
		/* https://www.postgresql.org/docs/current/index-locking.html */
		if (!IsMVCCSnapshot(scan->xs_snapshot))
			elog(ERROR, "non-MVCC snapshots are not supported with hnsw");

		/* Get scan value */
		value = GetScanValue(scan);

		/* Precompute quantized query vector for SQ8 indexes */
		if (so->support.is_sq8 && PointerIsValid(DatumGetPointer(value)))
		{
			if (so->support.is_halfvec)
			{
				HalfVector *hvec = DatumGetHalfVector(value);

				/* Check if already quantized */
				if (hvec->unused == 1)
				{
					/* Already quantized, just cache it */
					so->q_sq8 = (VectorSQ8 *) hvec;
				}
				else
				{
					/* Quantize and cache in tmpCtx so it persists across GetScanItems */
					MemoryContext quantCtx = MemoryContextSwitchTo(so->tmpCtx);

					so->q_sq8 = (VectorSQ8 *) palloc(VECTOR_SQ8_SIZE(hvec->dim));
					QuantizeHalfVector(hvec, so->q_sq8);

					MemoryContextSwitchTo(quantCtx);

					/* Use the quantized version as query value */
					value = PointerGetDatum(so->q_sq8);
				}
			}
			else
			{
				Vector	   *vec = DatumGetVector(value);

				/* Check if already quantized */
				if (vec->unused == 1)
				{
					/* Already quantized, just cache it */
					so->q_sq8 = (VectorSQ8 *) vec;
				}
				else
				{
					/* Quantize and cache in tmpCtx so it persists across GetScanItems */
					MemoryContext quantCtx = MemoryContextSwitchTo(so->tmpCtx);

					so->q_sq8 = (VectorSQ8 *) palloc(VECTOR_SQ8_SIZE(vec->dim));
					QuantizeVector(vec, so->q_sq8);

					MemoryContextSwitchTo(quantCtx);

					/* Use the quantized version as query value */
					value = PointerGetDatum(so->q_sq8);
				}
			}
		}
		else
		{
			so->q_sq8 = NULL;
		}

		/*
		 * Try shared memory path first (zero-IO) if enabled
		 */
		if (HnswShmEnabled(scan->indexRelation))
		{
			so->w = GetScanItemsShm(scan, value);
			
			/* If shared memory graph is valid and returned results, use them */
			if (list_length(so->w) > 0)
			{
				so->first = false;
				/* Skip to result processing - no disk locks needed */
				goto process_results;
			}
			/* Fall through to disk path if shared memory not available */
		}

		/*
		 * Get a shared lock. This allows vacuum to ensure no in-flight scans
		 * before marking tuples as deleted.
		 */
		LockPage(scan->indexRelation, HNSW_SCAN_LOCK, ShareLock);

		so->w = GetScanItems(scan, value);

		/* Release shared lock */
		UnlockPage(scan->indexRelation, HNSW_SCAN_LOCK, ShareLock);

		so->first = false;

#if defined(HNSW_MEMORY)
		ShowMemoryUsage(so);
#endif
	}

process_results:
	for (;;)
	{
		char	   *base = NULL;
		HnswSearchCandidate *sc;
		HnswElement element;
		ItemPointer heaptid;
		bool		usingShmGraph = HnswShmEnabled(scan->indexRelation);
		HnswShmGraph *shmGraph = usingShmGraph ? HnswShmGet(scan->indexRelation) : NULL;

		/* DEBUG: Log entry to process_results */
		if (so->tuples < 2)
		{
			elog(LOG, "HnswShm process_results VERSION_FIX_V2: usingShmGraph=%d, shmGraph=%p, w_len=%d, tuples=%ld",
				 usingShmGraph, (void*)shmGraph, list_length(so->w), (long)so->tuples);
			if (shmGraph)
				elog(LOG, "HnswShm process_results: shmGraph->valid=%d, numElements=%d", 
					 shmGraph->valid, shmGraph->numElements);
		}

		if (list_length(so->w) == 0)
		{
			if (hnsw_iterative_scan == HNSW_ITERATIVE_SCAN_OFF)
				break;

			/* Empty index */
			if (so->discarded == NULL)
				break;

			/* Reached max number of tuples or memory limit */
			if (so->tuples >= hnsw_max_scan_tuples || MemoryContextMemAllocated(so->tmpCtx, false) > so->maxMemory)
			{
				if (pairingheap_is_empty(so->discarded))
					break;

				/* Return remaining tuples */
				so->w = lappend(so->w, HnswGetSearchCandidate(w_node, pairingheap_remove_first(so->discarded)));
			}
			else
			{
				/*
				 * Locking ensures when neighbors are read, the elements they
				 * reference will not be deleted (and replaced) during the
				 * iteration.
				 *
				 * Elements loaded into memory on previous iterations may have
				 * been deleted (and replaced), so when reading neighbors, the
				 * element version must be checked.
				 */
				if (!usingShmGraph)
				{
					LockPage(scan->indexRelation, HNSW_SCAN_LOCK, ShareLock);
					so->w = ResumeScanItems(scan);
					UnlockPage(scan->indexRelation, HNSW_SCAN_LOCK, ShareLock);
				}
				/* For shm path, no resume support yet - just return empty */

#if defined(HNSW_MEMORY)
				ShowMemoryUsage(so);
#endif
			}

			if (list_length(so->w) == 0)
				break;
		}

		sc = llast(so->w);
		
		/* Handle shared memory vs disk results differently */
		if (usingShmGraph && shmGraph != NULL && shmGraph->valid)
		{
			/* Shared memory path: element index is stored in relptr offset */
			int elemIdx = sc->element.relptr.relptr_off - 1;
			HnswShmElement *shmElem = HnswShmGetElement(shmGraph, elemIdx);
			ItemPointerData *tids;
			int totalTids;
			int usedTids;
			ShmElemUsageEntry *usageEntry;
			bool found;
			
			/* DEBUG: Log first few elements */
			if (so->tuples < 3)
			{
				elog(LOG, "HnswShm process_results: elemIdx=%d, shmElem=%p", 
					 elemIdx, (void*)shmElem);
				if (shmElem)
					elog(LOG, "HnswShm process_results: heaptidsLength=%d, blkno=%u, offno=%u",
						 shmElem->heaptidsLength, shmElem->blkno, shmElem->offno);
			}
			
			if (shmElem == NULL || shmElem->heaptidsLength == 0)
			{
				so->w = list_delete_last(so->w);
				continue;
			}
			
			/* Initialize usage tracking hash table if needed */
			if (so->shmElemUsage == NULL)
			{
				HASHCTL hashctl;
				
				memset(&hashctl, 0, sizeof(hashctl));
				hashctl.keysize = sizeof(int);
				hashctl.entrysize = sizeof(ShmElemUsageEntry);
				hashctl.hcxt = so->tmpCtx;
				so->shmElemUsage = hash_create("ShmElemUsage",
											   256,
											   &hashctl,
											   HASH_ELEM | HASH_BLOBS | HASH_CONTEXT);
			}
			
			/* Get or create usage entry for this element */
			usageEntry = (ShmElemUsageEntry *) hash_search(so->shmElemUsage,
														   &elemIdx,
														   HASH_ENTER,
														   &found);
			if (!found)
				usageEntry->usedCount = 0;
			
			/* Get HeapTID count from shared memory (read-only) */
			totalTids = shmElem->heaptidsLength;
			usedTids = usageEntry->usedCount;
			
			/* Check if all HeapTIDs for this element have been returned */
			if (usedTids >= totalTids)
			{
				so->w = list_delete_last(so->w);
				continue;
			}
			
			/* Get HeapTID from shared memory (read-only access) */
			tids = HnswShmGetHeapTids(shmGraph, shmElem);
			
			/* DEBUG: Log HeapTID info for first few results */
			if (so->tuples < 5)
			{
				elog(LOG, "HnswShm Query: elemIdx=%d, blkno=%u, offno=%u, totalTids=%d, usedTids=%d",
					 elemIdx, shmElem->blkno, shmElem->offno, totalTids, usedTids);
				if (tids != NULL && usedTids < totalTids)
				{
					ItemPointerData *tid0 = &tids[0];
					ItemPointerData *tidN = &tids[usedTids];
					elog(LOG, "HnswShm Query: tid[0]=(%u,%u), tid[usedTids]=(%u,%u)",
						 ItemPointerGetBlockNumber(tid0), ItemPointerGetOffsetNumber(tid0),
						 ItemPointerGetBlockNumber(tidN), ItemPointerGetOffsetNumber(tidN));
				}
			}
			
			/* 
			 * Fix: HeapTIDs are stored from index 0 forward, not backward!
			 * Use usedTids as index directly instead of reversing
			 */
			heaptid = &tids[usedTids];
			
			/* Increment local usage counter (not modifying shared memory!) */
			usageEntry->usedCount++;
		}
		else
		{
			/* Original disk path */
			element = HnswPtrAccess(base, sc->element);

			/* Move to next element if no valid heap TIDs */
			if (element->heaptidsLength == 0)
			{
				so->w = list_delete_last(so->w);

				/* Mark memory as free for next iteration */
				if (hnsw_iterative_scan != HNSW_ITERATIVE_SCAN_OFF)
				{
					pfree(element);
					pfree(sc);
				}

				continue;
			}

			heaptid = &element->heaptids[--element->heaptidsLength];
		}

		if (hnsw_iterative_scan == HNSW_ITERATIVE_SCAN_STRICT)
		{
			if (sc->distance < so->previousDistance)
				continue;

			so->previousDistance = sc->distance;
		}

		MemoryContextSwitchTo(oldCtx);

		scan->xs_heaptid = *heaptid;
		scan->xs_recheck = false;
		scan->xs_recheckorderby = false;
		return true;
	}

	MemoryContextSwitchTo(oldCtx);
	return false;
}

/*
 * End a scan and release resources
 */
void
hnswendscan(IndexScanDesc scan)
{
	HnswScanOpaque so = (HnswScanOpaque) scan->opaque;

	MemoryContextDelete(so->tmpCtx);

	pfree(so);
	scan->opaque = NULL;
}
