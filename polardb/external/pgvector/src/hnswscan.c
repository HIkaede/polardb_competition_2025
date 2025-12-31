#include "postgres.h"

#include <float.h>
#include <math.h>

#include "access/relscan.h"
#include "hnsw.h"
#include "pgstat.h"
#include "port/atomics.h"
#include "storage/barrier.h"
#include "storage/bufmgr.h"
#include "storage/lmgr.h"
#include "utils/float.h"
#include "utils/memutils.h"

/*
 * Allocate enough room for the largest supported in-memory vector
 * representation (halfvec doubles max dims) with a small safety pad.
 */
#define HNSW_WARM_CACHE_MAX_BYTES (HNSW_MAX_DIM * sizeof(float) * 2 + 64)
#define HNSW_WARM_GAIN_MIN 0.05
#define HNSW_WARM_GAIN_MED 0.35
#define HNSW_WARM_GAIN_HIGH 0.75

typedef struct HnswWarmCacheEntry
{
	pg_atomic_uint64 seq;		/* even = stable, odd = being written */
	bool		valid;
	Oid			indexRelid;
	BlockNumber blkno;
	OffsetNumber offno;
	int16		level;
	Size		valueSize;
	char		*data;
} HnswWarmCacheEntry;

typedef struct HnswWarmEntrySnapshot
{
	BlockNumber blkno;
	OffsetNumber offno;
	int16		level;
	double		distance;
} HnswWarmEntrySnapshot;

static MemoryContext hnswWarmCacheCtx = NULL;
static HnswWarmCacheEntry *hnswWarmCache = NULL;
static pg_atomic_uint64 hnswWarmClock;
static bool hnswWarmCacheInitialized = false;
static int		 hnswWarmCacheSize = 0;

static void HnswWarmCacheInit(int cacheSize);
static uint32 HnswWarmCacheNextSlot(void);
static bool HnswWarmEntryTryDistance(HnswWarmCacheEntry *entry, Oid relid, Datum value, HnswSupport *support, HnswWarmEntrySnapshot *snapshot);
static bool HnswMaybeUseWarmStart(Relation index, HnswSupport *support, Datum value, double baselineDistance, HnswQuery *q, HnswSearchCandidate **candidate, int *ef_override);
static void HnswWarmCacheStore(Relation index, Datum value, List *w);

static void
HnswWarmCacheInit(int cacheSize)
{
	MemoryContext oldCtx;
	int			i;

	if (cacheSize < HNSW_MIN_WARM_CACHE_SIZE)
		cacheSize = HNSW_MIN_WARM_CACHE_SIZE;
	if (cacheSize > HNSW_MAX_WARM_CACHE_SIZE)
		cacheSize = HNSW_MAX_WARM_CACHE_SIZE;

	if (hnswWarmCacheInitialized && cacheSize == hnswWarmCacheSize)
		return;

	if (hnswWarmCacheCtx == NULL)
	{
		oldCtx = MemoryContextSwitchTo(TopMemoryContext);
		hnswWarmCacheCtx = AllocSetContextCreate(TopMemoryContext,
									 "Hnsw warm start cache",
									 ALLOCSET_SMALL_SIZES);
		MemoryContextSwitchTo(oldCtx);
	}

	MemoryContextReset(hnswWarmCacheCtx);

	oldCtx = MemoryContextSwitchTo(hnswWarmCacheCtx);
	hnswWarmCache = MemoryContextAllocZero(hnswWarmCacheCtx, sizeof(HnswWarmCacheEntry) * cacheSize);
	for (i = 0; i < cacheSize; i++)
	{
		HnswWarmCacheEntry *entry = &hnswWarmCache[i];

		pg_atomic_init_u64(&entry->seq, 0);
		entry->data = MemoryContextAlloc(hnswWarmCacheCtx, HNSW_WARM_CACHE_MAX_BYTES);
		entry->valid = false;
		entry->valueSize = 0;
		entry->indexRelid = InvalidOid;
		entry->blkno = InvalidBlockNumber;
		entry->offno = InvalidOffsetNumber;
		entry->level = 0;
	}
	MemoryContextSwitchTo(oldCtx);

	pg_atomic_init_u64(&hnswWarmClock, 0);
	hnswWarmCacheInitialized = true;
	hnswWarmCacheSize = cacheSize;
}

static uint32
HnswWarmCacheNextSlot(void)
{
	uint64		next;

	next = pg_atomic_fetch_add_u64(&hnswWarmClock, 1);

	if (hnswWarmCacheSize <= 0)
		return 0;

	return (uint32) ((next + 1) % hnswWarmCacheSize);
}

static bool
HnswWarmEntryTryDistance(HnswWarmCacheEntry *entry, Oid relid, Datum value, HnswSupport *support, HnswWarmEntrySnapshot *snapshot)
{
	uint64		seq1;
	uint64		seq2;

	if (!entry->valid || entry->data == NULL)
		return false;

	seq1 = pg_atomic_read_u64(&entry->seq);
	if (seq1 & 1)
		return false;

	pg_read_barrier();

	if (!entry->valid || entry->indexRelid != relid || entry->valueSize == 0)
		return false;

	pg_read_barrier();

	seq2 = pg_atomic_read_u64(&entry->seq);
	if (seq1 != seq2 || (seq2 & 1))
		return false;

	snapshot->distance = HnswComputeDistance(value, PointerGetDatum(entry->data), support);
	snapshot->blkno = entry->blkno;
	snapshot->offno = entry->offno;
	snapshot->level = entry->level;

	return true;
}

static bool
HnswMaybeUseWarmStart(Relation index, HnswSupport *support, Datum value, double baselineDistance, HnswQuery *q, HnswSearchCandidate **candidate, int *ef_override)
{
	Oid			relid = RelationGetRelid(index);
	HnswWarmEntrySnapshot bestSnapshot;
	double		bestDistance = get_float8_infinity();
	bool		found = false;
	int			cacheSize;
	double		baselineMag;
	double		improvement;
	double		gain;
	HnswElement warmEntry;

	cacheSize = HnswGetWarmCacheSize(index);
	HnswWarmCacheInit(cacheSize);

	if (!hnswWarmCacheInitialized || hnswWarmCacheSize <= 0 || !PointerIsValid(DatumGetPointer(value)))
		return false;

	for (int i = 0; i < hnswWarmCacheSize; i++)
	{
		HnswWarmEntrySnapshot snapshot;

		if (!HnswWarmEntryTryDistance(&hnswWarmCache[i], relid, value, support, &snapshot))
			continue;

		if (snapshot.distance < bestDistance)
		{
			bestDistance = snapshot.distance;
			bestSnapshot = snapshot;
			found = true;
		}
	}

	if (!found)
		return false;

	/* Compare improvement instead of absolute thresholds to stay metric agnostic. */
	baselineMag = Max(fabs(baselineDistance), fabs(bestDistance));
	improvement = baselineDistance - bestDistance;
	if (baselineMag < 1e-9)
		baselineMag = 1.0;

	gain = improvement / baselineMag;

	if (gain < HNSW_WARM_GAIN_MIN)
		return false;

	*ef_override = hnsw_ef_search;
	if (gain > HNSW_WARM_GAIN_HIGH || fabs(bestDistance) < 1e-6)
		*ef_override = Max(16, hnsw_ef_search / 2);
	else if (gain > HNSW_WARM_GAIN_MED)
		*ef_override = hnsw_ef_search;

	if (*ef_override < 1)
		*ef_override = 1;

	warmEntry = HnswInitElementFromBlock(bestSnapshot.blkno, bestSnapshot.offno);
	warmEntry->level = bestSnapshot.level;
	*candidate = HnswEntryCandidate(NULL, warmEntry, q, index, support, false);

	return true;
}

static void
HnswWarmCacheStore(Relation index, Datum value, List *w)
{
	HnswSearchCandidate *sc;
	HnswElement element;
	char	   *base = NULL;
	Size		size;
	uint32		slot;
	HnswWarmCacheEntry *entry;
	int			cacheSize;

	if (!PointerIsValid(DatumGetPointer(value)) || list_length(w) == 0)
		return;

	sc = llast(w);
	element = HnswPtrAccess(base, sc->element);

	if (element == NULL)
		return;

	size = VARSIZE_ANY(DatumGetPointer(value));

	if (size > HNSW_WARM_CACHE_MAX_BYTES)
		return;

	cacheSize = HnswGetWarmCacheSize(index);
	HnswWarmCacheInit(cacheSize);

	if (!hnswWarmCacheInitialized || hnswWarmCacheSize <= 0)
		return;

	slot = HnswWarmCacheNextSlot();
	entry = &hnswWarmCache[slot];

	/* seq lock: odd during write, even when stable */
	pg_atomic_fetch_add_u64(&entry->seq, 1);

	memcpy(entry->data, DatumGetPointer(value), size);
	pg_write_barrier();

	entry->valueSize = size;
	entry->indexRelid = RelationGetRelid(index);
	entry->blkno = element->blkno;
	entry->offno = element->offno;
	entry->level = element->level;
	entry->valid = true;

	pg_write_barrier();
	pg_atomic_fetch_add_u64(&entry->seq, 1);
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
	HnswSearchCandidate *entryCandidate;
	HnswSearchCandidate *warmCandidate = NULL;
	int			groundEf = hnsw_ef_search;
	double		baselineDistance;

	/* Get m and entry point */
	HnswGetMetaPageInfo(index, &m, &entryPoint);

	q->value = value;
	so->m = m;

	if (entryPoint == NULL)
		return NIL;

	entryCandidate = HnswEntryCandidate(base, entryPoint, q, index, support, false);
	baselineDistance = entryCandidate->distance;

	if (HnswMaybeUseWarmStart(index, support, value, baselineDistance, q, &warmCandidate, &groundEf))
	{
		ep = list_make1(warmCandidate);
		w = HnswSearchLayer(base, q, ep, groundEf, 0, index, support, m, false, NULL, &so->v, hnsw_iterative_scan != HNSW_ITERATIVE_SCAN_OFF ? &so->discarded : NULL, true, &so->tuples, patience);
		HnswWarmCacheStore(index, value, w);
		pfree(entryCandidate);
		return w;
	}

	ep = list_make1(entryCandidate);

	for (int lc = entryPoint->level; lc >= 1; lc--)
	{
		w = HnswSearchLayer(base, q, ep, 1, lc, index, support, m, false, NULL, NULL, NULL, true, NULL, patience);
		ep = w;
	}

	w = HnswSearchLayer(base, q, ep, hnsw_ef_search, 0, index, support, m, false, NULL, &so->v, hnsw_iterative_scan != HNSW_ITERATIVE_SCAN_OFF ? &so->discarded : NULL, true, &so->tuples, patience);
	HnswWarmCacheStore(index, value, w);

	return w;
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
