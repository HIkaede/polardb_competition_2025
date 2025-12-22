#include "postgres.h"

#include "access/relscan.h"
#include "hnsw.h"
#include "pgstat.h"
#include "storage/bufmgr.h"
#include "storage/lmgr.h"
#include "utils/float.h"
#include "utils/memutils.h"

/* Forward declarations */
static List *GetScanItems(IndexScanDesc scan, Datum value);
static List *ResumeScanItems(IndexScanDesc scan);
static List *HnswPQRerank(IndexScanDesc scan, List *candidates, Datum queryValue);

/*
 * Comparison function for sorting candidates by distance
 */
static int
HnswSearchCandidateCompare(const ListCell *a, const ListCell *b)
{
	const HnswSearchCandidate *ca = (const HnswSearchCandidate *) lfirst(a);
	const HnswSearchCandidate *cb = (const HnswSearchCandidate *) lfirst(b);
	
	if (ca->distance < cb->distance)
		return -1;
	else if (ca->distance > cb->distance)
		return 1;
	return 0;
}

/*
 * Rerank candidates using original vector distance
 * Returns reranked list sorted by distance
 */
static List *
HnswPQRerank(IndexScanDesc scan, List *candidates, Datum queryValue)
{
	HnswScanOpaque so = (HnswScanOpaque) scan->opaque;
	Relation index = scan->indexRelation;
	Vector *queryVec = DatumGetVector(queryValue);
	ListCell *lc;
	int candidateCount = list_length(candidates);
	int rerankCount;
	char *base = NULL;  /* Base pointer for HnswPtrAccess */
	
	/* Calculate rerank count: use ef_search as rerank scope */
	rerankCount = Min(candidateCount, hnsw_ef_search);
	
	ereport(DEBUG1, 
			(errmsg("PQ rerank: processing %d candidates (rerank top %d)", 
					candidateCount, rerankCount)));
	
	/* Rerank top candidates */
	int count = 0;
	foreach(lc, candidates)
	{
		HnswSearchCandidate *sc = (HnswSearchCandidate *) lfirst(lc);
		HnswElement element = HnswPtrAccess(base, sc->element);
		
		if (count < rerankCount)
		{
			/* Load original vector and recompute exact distance */
			Buffer buf = ReadBuffer(index, element->blkno);
			LockBuffer(buf, BUFFER_LOCK_SHARE);
			Page page = BufferGetPage(buf);
			HnswElementTuple etup = (HnswElementTuple) PageGetItem(page, 
												PageGetItemId(page, element->offno));
			
			/* Check if stored as PQ (encoding field in unused position) */
			Vector *storedVec = (Vector *) &etup->data;
			if (storedVec->unused == PQ_ENCODING_STANDARD || storedVec->unused == PQ_ENCODING_SHUFFLE)
			{
				VectorPQ *pqVec = (VectorPQ *) storedVec;
				/* Recompute using centroid reconstruction */
				sc->distance = (double) PQRerankL2Distance(pqVec, queryVec, so->support.pqCodebook);
			}
			/* else: already original vector, distance is accurate */
			
			UnlockReleaseBuffer(buf);
		}
		
		count++;
	}
	
	/* Re-sort by updated distances */
	list_sort(candidates, HnswSearchCandidateCompare);
	
	return candidates;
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

	/* Set support functions */
	HnswInitSupport(&so->support, index);

	/* Load PQ codebook if PQ mode is enabled */
	if (so->support.is_pq)
	{
		so->support.pqCodebook = PQLoadCodebook(index);
		if (so->support.pqCodebook == NULL)
		{
			/* Codebook not found, disable PQ mode for this scan */
			so->support.is_pq = false;
		}
		else
		{
			/* Also load SDC table if available */
			BlockNumber sdcBlkno = HnswGetSdcTableBlkno(index);
			so->support.pqSdcTable = PQLoadSDCTable(index, sdcBlkno);
		}
	}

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
	so->q_pq_dist = NULL;	/* Reset cached PQ distance table */
	so->q.pq_dist = NULL;	/* Reset query PQ distance table pointer */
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

		/* Precompute PQ distance table for PQ mode */
		if (so->support.is_pq && so->support.pqCodebook != NULL && PointerIsValid(DatumGetPointer(value)))
		{
			MemoryContext pqCtx = MemoryContextSwitchTo(so->tmpCtx);

			/* Always use quantized distance table for better memory bandwidth */
			if (so->support.is_halfvec)
			{
				HalfVector *hvec = DatumGetHalfVector(value);
				so->q_pq_dist = PQComputeDistTableHalfVec(hvec, so->support.pqCodebook, true);
			}
			else
			{
				Vector *vec = DatumGetVector(value);
				so->q_pq_dist = PQComputeDistTable(vec, so->support.pqCodebook, true);
			}

			so->q.pq_dist = so->q_pq_dist;  /* Link to query structure for ADC */

			MemoryContextSwitchTo(pqCtx);
		}
		else
		{
			so->q_pq_dist = NULL;
			so->q.pq_dist = NULL;
		}

		/*
		 * Get a shared lock. This allows vacuum to ensure no in-flight scans
		 * before marking tuples as deleted.
		 */
		LockPage(scan->indexRelation, HNSW_SCAN_LOCK, ShareLock);

		so->w = GetScanItems(scan, value);

		/* Release shared lock */
		UnlockPage(scan->indexRelation, HNSW_SCAN_LOCK, ShareLock);

		/* Apply PQ rerank if enabled */
		if (so->support.pq_rerank && so->support.is_pq && 
			so->support.pqCodebook != NULL && so->q_pq_dist != NULL &&
			list_length(so->w) > 0)
		{
			so->w = HnswPQRerank(scan, so->w, value);
		}

		so->first = false;

#if defined(HNSW_MEMORY)
		ShowMemoryUsage(so);
#endif
	}

	for (;;)
	{
		char	   *base = NULL;
		HnswSearchCandidate *sc;
		HnswElement element;
		ItemPointer heaptid;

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
				LockPage(scan->indexRelation, HNSW_SCAN_LOCK, ShareLock);

				so->w = ResumeScanItems(scan);

				UnlockPage(scan->indexRelation, HNSW_SCAN_LOCK, ShareLock);

#if defined(HNSW_MEMORY)
				ShowMemoryUsage(so);
#endif
			}

			if (list_length(so->w) == 0)
				break;
		}

		sc = llast(so->w);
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
