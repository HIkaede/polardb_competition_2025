#include "postgres.h"

#include <math.h>

#include "access/generic_xlog.h"
#include "catalog/pg_type.h"
#include "catalog/pg_type_d.h"
#include "common/hashfn.h"
#include "bitutils.h"
#include "fmgr.h"
#include "hnsw.h"
#include "halfutils.h"
#include "lib/pairingheap.h"
#include "sparsevec.h"
#include "storage/bufmgr.h"
#include "utils/datum.h"
#include "utils/memdebug.h"
#include "utils/rel.h"
#include "hnswreorder.h"

#if defined(USE_TARGET_CLONES)
#define VECTOR_TARGET_CLONES __attribute__((target_clones("default", "avx2", "avx512f", "fma")))
#else
#define VECTOR_TARGET_CLONES
#endif

#if PG_VERSION_NUM >= 160000
#include "varatt.h"
#endif

/* Local helpers for fast bit-packing and Hamming distance */
VECTOR_TARGET_CLONES static inline void
HnswBinarySignatureFromFloat(const float *x, int dim, uint64 *out, int dimBlocks)
{
	for (int b = 0; b < dimBlocks; b++)
	{
		uint64		word = 0;
		int			base = b * 64;
		int			limit = dim - base;
		const float *px = x + base;

		if (limit > 64)
			limit = 64;

		/* Branchless packing to reduce mispredicts */
		int i = 0;
		for (; i + 7 < limit; i += 8)
		{
			word |= (uint64) (px[i] > 0) << (i + 0);
			word |= (uint64) (px[i + 1] > 0) << (i + 1);
			word |= (uint64) (px[i + 2] > 0) << (i + 2);
			word |= (uint64) (px[i + 3] > 0) << (i + 3);
			word |= (uint64) (px[i + 4] > 0) << (i + 4);
			word |= (uint64) (px[i + 5] > 0) << (i + 5);
			word |= (uint64) (px[i + 6] > 0) << (i + 6);
			word |= (uint64) (px[i + 7] > 0) << (i + 7);
		}
		for (; i < limit; i++)
			word |= (uint64) (px[i] > 0) << i;

		out[b] = word;
	}
}

VECTOR_TARGET_CLONES static inline void
HnswBinarySignatureFromSQ8(const VectorSQ8 *sq8, int dim, uint64 *out, int dimBlocks)
{
	float		minv = sq8->min;
	float		scale = sq8->scale;
	const uint8 *data = sq8->data;
	int			limitDim = Min(dim, (int) sq8->dim);

	/* Avoid division by zero; if scale is zero, values are constant */
	if (scale == 0)
	{
		bool		allPositive = minv > 0;
		for (int b = 0; b < dimBlocks; b++)
			out[b] = allPositive ? UINT64CONST(0xFFFFFFFFFFFFFFFF) : 0;
		return;
	}

	float		threshold = -minv / scale;

	for (int b = 0; b < dimBlocks; b++)
	{
		uint64		word = 0;
		int			base = b * 64;
		int			limit = limitDim - base;
		const uint8 *pd = data + base;

		if (limit <= 0)
		{
			out[b] = 0;
			continue;
		}

		if (limit > 64)
			limit = 64;

		int i = 0;
		for (; i + 7 < limit; i += 8)
		{
			word |= (uint64) (pd[i] > threshold) << (i + 0);
			word |= (uint64) (pd[i + 1] > threshold) << (i + 1);
			word |= (uint64) (pd[i + 2] > threshold) << (i + 2);
			word |= (uint64) (pd[i + 3] > threshold) << (i + 3);
			word |= (uint64) (pd[i + 4] > threshold) << (i + 4);
			word |= (uint64) (pd[i + 5] > threshold) << (i + 5);
			word |= (uint64) (pd[i + 6] > threshold) << (i + 6);
			word |= (uint64) (pd[i + 7] > threshold) << (i + 7);
		}
		for (; i < limit; i++)
			word |= (uint64) (pd[i] > threshold) << i;

		out[b] = word;
	}
}

VECTOR_TARGET_CLONES static inline void
HnswBinarySignatureFromHalf(const HalfVector *hv, int dim, uint64 *out, int dimBlocks)
{
	int		limitDim = Min(dim, (int) hv->dim);

	for (int b = 0; b < dimBlocks; b++)
	{
		uint64		word = 0;
		int			base = b * 64;
		int			limit = limitDim - base;
		const uint16 *px = hv->x + base;

		if (limit <= 0)
		{
			out[b] = 0;
			continue;
		}

		if (limit > 64)
			limit = 64;

		int i = 0;
		for (; i + 3 < limit; i += 4)
		{
			word |= (uint64) (HalfToFloat4(px[i]) > 0) << (i + 0);
			word |= (uint64) (HalfToFloat4(px[i + 1]) > 0) << (i + 1);
			word |= (uint64) (HalfToFloat4(px[i + 2]) > 0) << (i + 2);
			word |= (uint64) (HalfToFloat4(px[i + 3]) > 0) << (i + 3);
		}
		for (; i < limit; i++)
			word |= (uint64) (HalfToFloat4(px[i]) > 0) << i;

		out[b] = word;
	}
}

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

/* TID hash table */
static uint32
hash_tid(ItemPointerData tid)
{
	union
	{
		uint64		i;
		ItemPointerData tid;
	}			x;

	/* Initialize unused bytes */
	x.i = 0;
	x.tid = tid;

	return murmurhash64(x.i);
}

#define SH_PREFIX		tidhash
#define SH_ELEMENT_TYPE	TidHashEntry
#define SH_KEY_TYPE		ItemPointerData
#define	SH_KEY			tid
#define SH_HASH_KEY(tb, key)	hash_tid(key)
#define SH_EQUAL(tb, a, b)		ItemPointerEquals(&a, &b)
#define	SH_SCOPE		extern
#define SH_DEFINE
#include "lib/simplehash.h"

/* Pointer hash table */
static uint32
hash_pointer(uintptr_t ptr)
{
#if SIZEOF_VOID_P == 8
	return murmurhash64((uint64) ptr);
#else
	return murmurhash32((uint32) ptr);
#endif
}

#define SH_PREFIX		pointerhash
#define SH_ELEMENT_TYPE	PointerHashEntry
#define SH_KEY_TYPE		uintptr_t
#define	SH_KEY			ptr
#define SH_HASH_KEY(tb, key)	hash_pointer(key)
#define SH_EQUAL(tb, a, b)		(a == b)
#define	SH_SCOPE		extern
#define SH_DEFINE
#include "lib/simplehash.h"

/* Offset hash table */
static uint32
hash_offset(Size offset)
{
#if SIZEOF_SIZE_T == 8
	return murmurhash64((uint64) offset);
#else
	return murmurhash32((uint32) offset);
#endif
}

#define SH_PREFIX		offsethash
#define SH_ELEMENT_TYPE	OffsetHashEntry
#define SH_KEY_TYPE		Size
#define	SH_KEY			offset
#define SH_HASH_KEY(tb, key)	hash_offset(key)
#define SH_EQUAL(tb, a, b)		(a == b)
#define	SH_SCOPE		extern
#define SH_DEFINE
#include "lib/simplehash.h"

/*
 * Get the max number of connections in an upper layer for each element in the index
 */
int
HnswGetM(Relation index)
{
	HnswOptions *opts = (HnswOptions *) index->rd_options;

	if (opts)
		return opts->m;

	return HNSW_DEFAULT_M;
}

/*
 * Get the size of the dynamic candidate list in the index
 */
int
HnswGetEfConstruction(Relation index)
{
	HnswOptions *opts = (HnswOptions *) index->rd_options;

	if (opts)
		return opts->efConstruction;

	return HNSW_DEFAULT_EF_CONSTRUCTION;
}

/*
 * Get the patience limit for search in the index
 */
int
HnswGetPatience(Relation index)
{
	HnswOptions *opts = (HnswOptions *) index->rd_options;

	if (opts)
		return opts->patience;

	return HNSW_DEFAULT_PATIENCE;
}

/*
 * Get the Gorder window size for graph reordering
 */
int
HnswGetGorderWindowSize(Relation index)
{
	HnswOptions *opts = (HnswOptions *) index->rd_options;

	if (opts)
		return opts->gorderWindowSize;

	return GORDER_DEFAULT_WINDOW_SIZE;
}

/*
 * Get proc
 */
FmgrInfo *
HnswOptionalProcInfo(Relation index, uint16 procnum)
{
	if (!OidIsValid(index_getprocid(index, 1, procnum)))
		return NULL;

	return index_getprocinfo(index, 1, procnum);
}

extern Datum l2_distance(PG_FUNCTION_ARGS);
extern Datum vector_l2_squared_distance(PG_FUNCTION_ARGS);
extern Datum inner_product(PG_FUNCTION_ARGS);
extern Datum vector_negative_inner_product(PG_FUNCTION_ARGS);
extern Datum cosine_distance(PG_FUNCTION_ARGS);

/* HalfVec distance functions */
extern Datum halfvec_l2_distance(PG_FUNCTION_ARGS);
extern Datum halfvec_l2_squared_distance(PG_FUNCTION_ARGS);
extern Datum halfvec_inner_product(PG_FUNCTION_ARGS);
extern Datum halfvec_negative_inner_product(PG_FUNCTION_ARGS);
extern Datum halfvec_cosine_distance(PG_FUNCTION_ARGS);
extern Datum halfvec_l2_normalize(PG_FUNCTION_ARGS);

/*
 * Init support functions
 */
void
HnswInitSupport(HnswSupport * support, Relation index)
{
	const HnswTypeInfo *typeInfo;

	support->procinfo = index_getprocinfo(index, 1, HNSW_DISTANCE_PROC);
	support->collation = index->rd_indcollation[0];
	support->normprocinfo = HnswOptionalProcInfo(index, HNSW_NORM_PROC);

	typeInfo = HnswGetTypeInfo(index);

	/* Check for Vector type SQ8 support */
	support->is_sq8 = (typeInfo->normalize == l2_normalize) &&
					  (support->procinfo->fn_addr == l2_distance ||
					   support->procinfo->fn_addr == vector_l2_squared_distance ||
					   support->procinfo->fn_addr == inner_product ||
					   support->procinfo->fn_addr == vector_negative_inner_product ||
					   support->procinfo->fn_addr == cosine_distance);
	support->is_halfvec = false;

	/* Check for HalfVector type SQ8 support */
	if (!support->is_sq8 && typeInfo->normalize == halfvec_l2_normalize)
	{
		support->is_sq8 = (support->procinfo->fn_addr == halfvec_l2_distance ||
						   support->procinfo->fn_addr == halfvec_l2_squared_distance ||
						   support->procinfo->fn_addr == halfvec_inner_product ||
						   support->procinfo->fn_addr == halfvec_negative_inner_product ||
						   support->procinfo->fn_addr == halfvec_cosine_distance);
		support->is_halfvec = support->is_sq8;
	}

	/* Determine distance type for Vector */
	if (support->procinfo->fn_addr == l2_distance ||
		support->procinfo->fn_addr == vector_l2_squared_distance)
		support->distType = HNSW_DIST_L2;
	else if (support->procinfo->fn_addr == inner_product)
		support->distType = HNSW_DIST_IP;
	else if (support->procinfo->fn_addr == vector_negative_inner_product)
		support->distType = HNSW_DIST_NEG_IP;
	else if (support->procinfo->fn_addr == cosine_distance)
		support->distType = HNSW_DIST_COSINE;
	/* Determine distance type for HalfVector */
	else if (support->procinfo->fn_addr == halfvec_l2_distance ||
			 support->procinfo->fn_addr == halfvec_l2_squared_distance)
		support->distType = HNSW_DIST_L2;
	else if (support->procinfo->fn_addr == halfvec_inner_product)
		support->distType = HNSW_DIST_IP;
	else if (support->procinfo->fn_addr == halfvec_negative_inner_product)
		support->distType = HNSW_DIST_NEG_IP;
	else if (support->procinfo->fn_addr == halfvec_cosine_distance)
		support->distType = HNSW_DIST_COSINE;
	else
		support->distType = HNSW_DIST_OTHER;
}

/*
 * Normalize value
 */
Datum
HnswNormValue(const HnswTypeInfo * typeInfo, Oid collation, Datum value)
{
	return DirectFunctionCall1Coll(typeInfo->normalize, collation, value);
}

/*
 * Check if non-zero norm
 */
bool
HnswCheckNorm(HnswSupport * support, Datum value)
{
	return DatumGetFloat8(FunctionCall1Coll(support->normprocinfo, support->collation, value)) > 0;
}

/*
 * New buffer
 */
Buffer
HnswNewBuffer(Relation index, ForkNumber forkNum)
{
	Buffer		buf = ReadBufferExtended(index, forkNum, P_NEW, RBM_NORMAL, NULL);

	LockBuffer(buf, BUFFER_LOCK_EXCLUSIVE);
	return buf;
}

/*
 * Init page
 */
void
HnswInitPage(Buffer buf, Page page)
{
	PageInit(page, BufferGetPageSize(buf), sizeof(HnswPageOpaqueData));
	HnswPageGetOpaque(page)->nextblkno = InvalidBlockNumber;
	HnswPageGetOpaque(page)->page_id = HNSW_PAGE_ID;
}

/*
 * Allocate a neighbor array
 */
HnswNeighborArray *
HnswInitNeighborArray(int lm, HnswAllocator * allocator)
{
	HnswNeighborArray *a = HnswAlloc(allocator, HNSW_NEIGHBOR_ARRAY_SIZE(lm));

	a->length = 0;
	a->closerSet = false;
	return a;
}

/*
 * Allocate neighbors
 */
void
HnswInitNeighbors(char *base, HnswElement element, int m, HnswAllocator * allocator)
{
	int			level = element->level;
	HnswNeighborArrayPtr *neighborList = (HnswNeighborArrayPtr *) HnswAlloc(allocator, sizeof(HnswNeighborArrayPtr) * (level + 1));

	HnswPtrStore(base, element->neighbors, neighborList);

	for (int lc = 0; lc <= level; lc++)
		HnswPtrStore(base, neighborList[lc], HnswInitNeighborArray(HnswGetLayerM(m, lc), allocator));
}

/*
 * Allocate memory from the allocator
 */
void *
HnswAlloc(HnswAllocator * allocator, Size size)
{
	if (allocator)
		return (*(allocator)->alloc) (size, (allocator)->state);

	return palloc(size);
}

/*
 * Allocate an element
 */
HnswElement
HnswInitElement(char *base, ItemPointer heaptid, int m, double ml, int maxLevel, HnswAllocator * allocator)
{
	HnswElement element = HnswAlloc(allocator, sizeof(HnswElementData));

	int			level = (int) (-log(RandomDouble()) * ml);

	/* Cap level */
	if (level > maxLevel)
		level = maxLevel;

	element->heaptidsLength = 0;
	HnswAddHeapTid(element, heaptid);

	element->level = level;
	element->deleted = 0;
	/* Start at one to make it easier to find issues */
	element->version = 1;

	HnswInitNeighbors(base, element, m, allocator);

	HnswPtrStore(base, element->value, (Pointer) NULL);

	return element;
}

/*
 * Add a heap TID to an element
 */
void
HnswAddHeapTid(HnswElement element, ItemPointer heaptid)
{
	element->heaptids[element->heaptidsLength++] = *heaptid;
}

/*
 * Allocate an element from block and offset numbers
 */
HnswElement
HnswInitElementFromBlock(BlockNumber blkno, OffsetNumber offno)
{
	HnswElement element = palloc(sizeof(HnswElementData));
	char	   *base = NULL;

	element->blkno = blkno;
	element->offno = offno;
	HnswPtrStore(base, element->neighbors, (HnswNeighborArrayPtr *) NULL);
	HnswPtrStore(base, element->value, (Pointer) NULL);
	return element;
}

/*
 * Get the metapage info
 */
void
HnswGetMetaPageInfo(Relation index, int *m, int *dimensions, HnswElement * entryPoint)
{
	Buffer		buf;
	Page		page;
	HnswMetaPage metap;

	buf = ReadBuffer(index, HNSW_METAPAGE_BLKNO);
	LockBuffer(buf, BUFFER_LOCK_SHARE);
	page = BufferGetPage(buf);
	metap = HnswPageGetMeta(page);

	if (unlikely(metap->magicNumber != HNSW_MAGIC_NUMBER))
		elog(ERROR, "hnsw index is not valid");

	if (m != NULL)
		*m = metap->m;

	if (dimensions != NULL)
		*dimensions = metap->dimensions;

	if (entryPoint != NULL)
	{
		if (BlockNumberIsValid(metap->entryBlkno))
		{
			*entryPoint = HnswInitElementFromBlock(metap->entryBlkno, metap->entryOffno);
			(*entryPoint)->level = metap->entryLevel;
		}
		else
			*entryPoint = NULL;
	}

	UnlockReleaseBuffer(buf);
}

/*
 * Get the entry point
 */
HnswElement
HnswGetEntryPoint(Relation index)
{
	HnswElement entryPoint;

	HnswGetMetaPageInfo(index, NULL, NULL, &entryPoint);

	return entryPoint;
}

/*
 * Update the metapage info
 */
static void
HnswUpdateMetaPageInfo(Page page, int updateEntry, HnswElement entryPoint, BlockNumber insertPage)
{
	HnswMetaPage metap = HnswPageGetMeta(page);

	if (updateEntry)
	{
		if (entryPoint == NULL)
		{
			metap->entryBlkno = InvalidBlockNumber;
			metap->entryOffno = InvalidOffsetNumber;
			metap->entryLevel = -1;
		}
		else if (entryPoint->level > metap->entryLevel || updateEntry == HNSW_UPDATE_ENTRY_ALWAYS)
		{
			metap->entryBlkno = entryPoint->blkno;
			metap->entryOffno = entryPoint->offno;
			metap->entryLevel = entryPoint->level;
		}
	}

	if (BlockNumberIsValid(insertPage))
		metap->insertPage = insertPage;
}

/*
 * Update the metapage
 */
void
HnswUpdateMetaPage(Relation index, int updateEntry, HnswElement entryPoint, BlockNumber insertPage, ForkNumber forkNum, bool building)
{
	Buffer		buf;
	Page		page;
	GenericXLogState *state;

	buf = ReadBufferExtended(index, forkNum, HNSW_METAPAGE_BLKNO, RBM_NORMAL, NULL);
	LockBuffer(buf, BUFFER_LOCK_EXCLUSIVE);
	if (building)
	{
		state = NULL;
		page = BufferGetPage(buf);
	}
	else
	{
		state = GenericXLogStart(index);
		page = GenericXLogRegisterBuffer(state, buf, 0);
	}

	HnswUpdateMetaPageInfo(page, updateEntry, entryPoint, insertPage);

	if (building)
		MarkBufferDirty(buf);
	else
		GenericXLogFinish(state);
	UnlockReleaseBuffer(buf);
}

/*
 * Form index value
 */
bool
HnswFormIndexValue(Datum *out, Datum *values, bool *isnull, const HnswTypeInfo * typeInfo, HnswSupport * support)
{
	/* Detoast once for all calls */
	Datum		value = PointerGetDatum(PG_DETOAST_DATUM(values[0]));

	/* Check value */
	if (typeInfo->checkValue != NULL)
		typeInfo->checkValue(DatumGetPointer(value));

	/* Normalize if needed */
	if (support->normprocinfo != NULL)
	{
		if (!HnswCheckNorm(support, value))
			return false;

		value = HnswNormValue(typeInfo, support->collation, value);
	}

	*out = value;

	return true;
}

/*
 * Set element tuple, except for neighbor info
 */
void
HnswSetElementTuple(char *base, HnswElementTuple etup, HnswElement element)
{
	Pointer		valuePtr = HnswPtrAccess(base, element->value);

	etup->type = HNSW_ELEMENT_TUPLE_TYPE;
	etup->level = element->level;
	etup->deleted = 0;
	etup->version = element->version;
	for (int i = 0; i < HNSW_HEAPTIDS; i++)
	{
		if (i < element->heaptidsLength)
			etup->heaptids[i] = element->heaptids[i];
		else
			ItemPointerSetInvalid(&etup->heaptids[i]);
	}
	memcpy(&etup->data, valuePtr, VARSIZE_ANY(valuePtr));
}

static inline int
HnswGetDatumDim(Datum value, const HnswSupport *support)
{
	if (DatumGetPointer(value) == NULL)
		return 0;

	if (support != NULL && support->is_sq8)
	{
		Vector		*vec = (Vector *) DatumGetPointer(value);

		if (vec->unused)
			return ((VectorSQ8 *) vec)->dim;
	}

	if (support != NULL && support->is_halfvec)
		return ((HalfVector *) DatumGetPointer(value))->dim;

	return ((Vector *) DatumGetPointer(value))->dim;
}

/*
 * Convert a vector datum into a binary signature (1 if > 0, else 0)
 */
void
HnswVectorToBinarySignature(const HnswSupport *support, Datum value, int dim, uint64 *out, int dimBlocks)
{
	if (out == NULL || dimBlocks <= 0 || dim <= 0 || DatumGetPointer(value) == NULL)
		return;

	memset(out, 0, sizeof(uint64) * (Size) dimBlocks);

	if (support != NULL && support->is_sq8)
	{
		Vector		*vec = (Vector *) DatumGetPointer(value);

		if (vec->unused)
		{
			HnswBinarySignatureFromSQ8((VectorSQ8 *) vec, dim, out, dimBlocks);
			return;
		}
	}

	if (support != NULL && support->is_halfvec)
	{
		HnswBinarySignatureFromHalf((HalfVector *) DatumGetPointer(value), dim, out, dimBlocks);
		return;
	}

	HnswBinarySignatureFromFloat(((Vector *) DatumGetPointer(value))->x, dim, out, dimBlocks);
}

/*
 * Compute Hamming distance between two signatures
 */
int
HnswHammingDistance(const uint64 *a, const uint64 *b, int dimBlocks)
{
	int			distance = 0;
	int			i = 0;

	for (; i + 3 < dimBlocks; i += 4)
	{
		distance += pg_popcount64(a[i] ^ b[i]);
		distance += pg_popcount64(a[i + 1] ^ b[i + 1]);
		distance += pg_popcount64(a[i + 2] ^ b[i + 2]);
		distance += pg_popcount64(a[i + 3] ^ b[i + 3]);
	}

	for (; i < dimBlocks; i++)
		distance += pg_popcount64(a[i] ^ b[i]);

	return distance;
}

/*
 * Set neighbor tuple
 */
void
HnswSetNeighborTuple(char *base, HnswNeighborTuple ntup, HnswElement e, int m, int dimensions, const HnswSupport *support)
{
	int			idx = 0;
	int			count = (e->level + 2) * m;
	int			dimBlocks = HnswBqNumBlocks(dimensions);
	uint64		*bqBase = HnswNeighborTupleGetBqCode(ntup, m, 0, dimBlocks);

	ntup->type = HNSW_NEIGHBOR_TUPLE_TYPE;
	ntup->count = count;
	ntup->version = e->version;

	if (dimBlocks > 0)
		MemSet(bqBase, 0, sizeof(uint64) * (Size) dimBlocks * count);

	for (int lc = e->level; lc >= 0; lc--)
	{
		HnswNeighborArray *neighbors = HnswGetNeighbors(base, e, lc);
		int			lm = HnswGetLayerM(m, lc);

		for (int i = 0; i < lm; i++)
		{
			ItemPointer indextid = &ntup->indextids[idx++];
			uint64		*bqCode = dimBlocks > 0 ? HnswNeighborTupleGetBqCode(ntup, m, idx - 1, dimBlocks) : NULL;

			if (i < neighbors->length)
			{
				HnswCandidate *hc = &neighbors->items[i];
				HnswElement hce = HnswPtrAccess(base, hc->element);

				ItemPointerSet(indextid, hce->blkno, hce->offno);

				if (bqCode != NULL)
					HnswVectorToBinarySignature(support, HnswGetValue(base, hce), dimensions, bqCode, dimBlocks);
			}
			else
				ItemPointerSetInvalid(indextid);
		}
	}
}

/*
 * Load an element from a tuple
 */
void
HnswLoadElementFromTuple(HnswElement element, HnswElementTuple etup, bool loadHeaptids, bool loadVec)
{
	element->level = etup->level;
	element->deleted = etup->deleted;
	element->version = etup->version;
	element->neighborPage = ItemPointerGetBlockNumber(&etup->neighbortid);
	element->neighborOffno = ItemPointerGetOffsetNumber(&etup->neighbortid);
	element->heaptidsLength = 0;

	if (loadHeaptids)
	{
		for (int i = 0; i < HNSW_HEAPTIDS; i++)
		{
			/* Can stop at first invalid */
			if (!ItemPointerIsValid(&etup->heaptids[i]))
				break;

			HnswAddHeapTid(element, &etup->heaptids[i]);
		}
	}

	if (loadVec)
	{
		char	   *base = NULL;
		Datum		value = datumCopy(PointerGetDatum(&etup->data), false, -1);

		HnswPtrStore(base, element->value, DatumGetPointer(value));
	}
}

/*
 * Calculate the distance between values
 */
static inline double
HnswGetDistance(Datum a, Datum b, HnswSupport * support)
{
	/* Treat NULL query or index vectors as zero distance to match existing behavior */
	if (DatumGetPointer(a) == NULL || DatumGetPointer(b) == NULL)
		return 0;

	if (support->is_sq8)
	{
		/*
		 * For both Vector and HalfVector, the VectorSQ8 format uses unused=1 to mark
		 * quantized data. The mask logic works the same way:
		 * - mask = 0: both are original (Vector or HalfVector)
		 * - mask = 1: only va is SQ8
		 * - mask = 2: only vb is SQ8
		 * - mask = 3: both are SQ8
		 */
		Vector *va = (Vector *) DatumGetPointer(a);
		Vector *vb = (Vector *) DatumGetPointer(b);
		int mask = va->unused | (vb->unused << 1);

		if (support->is_halfvec)
		{
			/* HalfVector SQ8 distance calculations */
			switch (support->distType)
			{
				case HNSW_DIST_L2:
					switch (mask)
					{
						case 3:
							return L2SquaredDistanceSQ8((VectorSQ8 *) va, (VectorSQ8 *) vb);
						case 1:
							return L2SquaredDistanceSQ8ToHalfVector((VectorSQ8 *) va, (HalfVector *) vb);
						case 2:
							return L2SquaredDistanceSQ8ToHalfVector((VectorSQ8 *) vb, (HalfVector *) va);
					}
					break;
				case HNSW_DIST_IP:
					switch (mask)
					{
						case 3:
							return InnerProductSQ8((VectorSQ8 *) va, (VectorSQ8 *) vb);
						case 1:
							return InnerProductSQ8ToHalfVector((VectorSQ8 *) va, (HalfVector *) vb);
						case 2:
							return InnerProductSQ8ToHalfVector((VectorSQ8 *) vb, (HalfVector *) va);
					}
					break;
				case HNSW_DIST_NEG_IP:
					switch (mask)
					{
						case 3:
							return -InnerProductSQ8((VectorSQ8 *) va, (VectorSQ8 *) vb);
						case 1:
							return -InnerProductSQ8ToHalfVector((VectorSQ8 *) va, (HalfVector *) vb);
						case 2:
							return -InnerProductSQ8ToHalfVector((VectorSQ8 *) vb, (HalfVector *) va);
					}
					break;
				case HNSW_DIST_COSINE:
					switch (mask)
					{
						case 3:
							return CosineDistanceSQ8((VectorSQ8 *) va, (VectorSQ8 *) vb);
						case 1:
							return CosineDistanceSQ8ToHalfVector((VectorSQ8 *) va, (HalfVector *) vb);
						case 2:
							return CosineDistanceSQ8ToHalfVector((VectorSQ8 *) vb, (HalfVector *) va);
					}
					break;
				default:
					break;
			}
		}
		else
		{
			/* Vector SQ8 distance calculations */
			switch (support->distType)
			{
				case HNSW_DIST_L2:
					switch (mask)
					{
						case 3:
							return L2SquaredDistanceSQ8((VectorSQ8 *) va, (VectorSQ8 *) vb);
						case 1:
						case 2:
							elog(ERROR, "mixed SQ8 and non-SQ8 vectors are not supported for L2 distance");
					}
					break;
				case HNSW_DIST_IP:
					switch (mask)
					{
						case 3:
							return InnerProductSQ8((VectorSQ8 *) va, (VectorSQ8 *) vb);
						case 1:
							return InnerProductSQ8ToVector((VectorSQ8 *) va, vb);
						case 2:
							return InnerProductSQ8ToVector((VectorSQ8 *) vb, va);
					}
					break;
				case HNSW_DIST_NEG_IP:
					switch (mask)
					{
						case 3:
							return -InnerProductSQ8((VectorSQ8 *) va, (VectorSQ8 *) vb);
						case 1:
							return -InnerProductSQ8ToVector((VectorSQ8 *) va, vb);
						case 2:
							return -InnerProductSQ8ToVector((VectorSQ8 *) vb, va);
					}
					break;
				case HNSW_DIST_COSINE:
					switch (mask)
					{
						case 3:
							return CosineDistanceSQ8((VectorSQ8 *) va, (VectorSQ8 *) vb);
						case 1:
							return CosineDistanceSQ8ToVector((VectorSQ8 *) va, vb);
						case 2:
							return CosineDistanceSQ8ToVector((VectorSQ8 *) vb, va);
					}
					break;
				default:
					break;
			}
		}
	}

	return DatumGetFloat8(FunctionCall2Coll(support->procinfo, support->collation, a, b));
}

/*
 * Load an element and optionally get its distance from q
 */
static void
HnswLoadElementImpl(BlockNumber blkno, OffsetNumber offno, double *distance, HnswQuery * q, Relation index, HnswSupport * support, bool loadVec, double *maxDistance, HnswElement * element)
{
	Buffer		buf;
	Page		page;
	HnswElementTuple etup;

	/* Read vector */
	buf = ReadBuffer(index, blkno);
	//LockBuffer(buf, BUFFER_LOCK_SHARE);
	page = BufferGetPage(buf);

	etup = (HnswElementTuple) PageGetItem(page, PageGetItemId(page, offno));

	Assert(HnswIsElementTuple(etup));

	/* Calculate distance */
	if (distance != NULL)
	{
		if (DatumGetPointer(q->value) == NULL)
			*distance = 0;
		else
			*distance = HnswGetDistance(q->value, PointerGetDatum(&etup->data), support);
	}

	/* Load element */
	if (distance == NULL || maxDistance == NULL || *distance < *maxDistance)
	{
		if (*element == NULL)
			*element = HnswInitElementFromBlock(blkno, offno);

		HnswLoadElementFromTuple(*element, etup, true, loadVec);
	}

	ReleaseBuffer(buf);
}

/*
 * Load an element and optionally get its distance from q
 */
void
HnswLoadElement(HnswElement element, double *distance, HnswQuery * q, Relation index, HnswSupport * support, bool loadVec, double *maxDistance)
{
	HnswLoadElementImpl(element->blkno, element->offno, distance, q, index, support, loadVec, maxDistance, &element);
}

/*
 * Get the distance for an element
 */
static double
GetElementDistance(char *base, HnswElement element, HnswQuery * q, HnswSupport * support)
{
	Datum		value = HnswGetValue(base, element);

	return HnswGetDistance(q->value, value, support);
}

/*
 * Allocate a search candidate
 */
static HnswSearchCandidate *
HnswInitSearchCandidate(char *base, HnswElement element, double distance)
{
	HnswSearchCandidate *sc = palloc(sizeof(HnswSearchCandidate));

	HnswPtrStore(base, sc->element, element);
	sc->distance = distance;
	return sc;
}

/*
 * Create a candidate for the entry point
 */
HnswSearchCandidate *
HnswEntryCandidate(char *base, HnswElement entryPoint, HnswQuery * q, Relation index, HnswSupport * support, bool loadVec)
{
	bool		inMemory = index == NULL;
	double		distance;

	if (inMemory)
		distance = GetElementDistance(base, entryPoint, q, support);
	else
		HnswLoadElement(entryPoint, &distance, q, index, support, loadVec, NULL);

	return HnswInitSearchCandidate(base, entryPoint, distance);
}

/*
 * Compare candidate distances
 */
static int
CompareNearestCandidates(const pairingheap_node *a, const pairingheap_node *b, void *arg)
{
	if (HnswGetSearchCandidateConst(c_node, a)->distance < HnswGetSearchCandidateConst(c_node, b)->distance)
		return 1;

	if (HnswGetSearchCandidateConst(c_node, a)->distance > HnswGetSearchCandidateConst(c_node, b)->distance)
		return -1;

	return 0;
}

/*
 * Compare discarded candidate distances
 */
static int
CompareNearestDiscardedCandidates(const pairingheap_node *a, const pairingheap_node *b, void *arg)
{
	if (HnswGetSearchCandidateConst(w_node, a)->distance < HnswGetSearchCandidateConst(w_node, b)->distance)
		return 1;

	if (HnswGetSearchCandidateConst(w_node, a)->distance > HnswGetSearchCandidateConst(w_node, b)->distance)
		return -1;

	return 0;
}

/*
 * Compare candidate distances
 */
static int
CompareFurthestCandidates(const pairingheap_node *a, const pairingheap_node *b, void *arg)
{
	if (HnswGetSearchCandidateConst(w_node, a)->distance < HnswGetSearchCandidateConst(w_node, b)->distance)
		return -1;

	if (HnswGetSearchCandidateConst(w_node, a)->distance > HnswGetSearchCandidateConst(w_node, b)->distance)
		return 1;

	return 0;
}

/*
 * Init visited
 */
static inline void
InitVisited(char *base, visited_hash * v, bool inMemory, int ef, int m)
{
	if (!inMemory)
		v->tids = tidhash_create(CurrentMemoryContext, ef * m * 2, NULL);
	else if (base != NULL)
		v->offsets = offsethash_create(CurrentMemoryContext, ef * m * 2, NULL);
	else
		v->pointers = pointerhash_create(CurrentMemoryContext, ef * m * 2, NULL);
}

/*
 * Add to visited
 */
static inline void
AddToVisited(char *base, visited_hash * v, HnswElementPtr elementPtr, bool inMemory, bool *found)
{
	if (!inMemory)
	{
		HnswElement element = HnswPtrAccess(base, elementPtr);
		ItemPointerData indextid;

		ItemPointerSet(&indextid, element->blkno, element->offno);
		tidhash_insert(v->tids, indextid, found);
	}
	else if (base != NULL)
	{
		HnswElement element = HnswPtrAccess(base, elementPtr);

		offsethash_insert_hash(v->offsets, HnswPtrOffset(elementPtr), element->hash, found);
	}
	else
	{
		HnswElement element = HnswPtrAccess(base, elementPtr);

		pointerhash_insert_hash(v->pointers, (uintptr_t) HnswPtrPointer(elementPtr), element->hash, found);
	}
}

/*
 * Count element towards ef
 */
static inline bool
CountElement(HnswElement skipElement, HnswElement e)
{
	if (skipElement == NULL)
		return true;

	/* Ensure does not access heaptidsLength during in-memory build */
	pg_memory_barrier();

	/* Keep scan-build happy on Mac x86-64 */
	Assert(e);

	return e->heaptidsLength != 0;
}

/*
 * Load unvisited neighbors from memory
 */
static void
HnswLoadUnvisitedFromMemory(char *base, HnswElement element, HnswUnvisited * unvisited, int *unvisitedLength, visited_hash * v, int lc, HnswNeighborArray * localNeighborhood, Size neighborhoodSize)
{
	/* Get the neighborhood at layer lc */
	HnswNeighborArray *neighborhood = HnswGetNeighbors(base, element, lc);

	/* Copy neighborhood to local memory */
	LWLockAcquire(&element->lock, LW_SHARED);
	memcpy(localNeighborhood, neighborhood, neighborhoodSize);
	LWLockRelease(&element->lock);

	*unvisitedLength = 0;

	for (int i = 0; i < localNeighborhood->length; i++)
	{
		HnswCandidate *hc = &localNeighborhood->items[i];
		bool		found;

		AddToVisited(base, v, hc->element, true, &found);

		if (!found)
			unvisited[(*unvisitedLength)++].element = HnswPtrAccess(base, hc->element);
	}
}

/*
 * Load neighbor index TIDs
 */
bool
HnswLoadNeighborTids(HnswElement element, ItemPointerData *indextids, uint64 *bqCodes, int dimBlocks, Relation index, int m, int lm, int lc)
{
	Buffer		buf;
	Page		page;
	HnswNeighborTuple ntup;
	int			start;

	buf = ReadBuffer(index, element->neighborPage);
	LockBuffer(buf, BUFFER_LOCK_SHARE);
	page = BufferGetPage(buf);

	ntup = (HnswNeighborTuple) PageGetItem(page, PageGetItemId(page, element->neighborOffno));

	/*
	 * Ensure the neighbor tuple has not been deleted or replaced between
	 * index scan iterations
	 */
	if (ntup->version != element->version || ntup->count != (element->level + 2) * m)
	{
		UnlockReleaseBuffer(buf);
		return false;
	}

	/* Copy to minimize lock time */
	start = (element->level - lc) * m;
	memcpy(indextids, ntup->indextids + start, lm * sizeof(ItemPointerData));

	if (bqCodes != NULL && dimBlocks > 0)
		memcpy(bqCodes, HnswNeighborTupleGetBqCode(ntup, m, start, dimBlocks), (Size) lm * dimBlocks * sizeof(uint64));

	UnlockReleaseBuffer(buf);
	return true;
}

/*
 * Load unvisited neighbors from disk
 */
static void
HnswLoadUnvisitedFromDisk(HnswElement element, HnswUnvisited * unvisited, uint64 *bqCodes, int dimBlocks, int *unvisitedLength, visited_hash * v, Relation index, int m, int lm, int lc)
{
	ItemPointerData indextids[HNSW_MAX_M * 2];

	*unvisitedLength = 0;

	if (!HnswLoadNeighborTids(element, indextids, bqCodes, dimBlocks, index, m, lm, lc))
		return;

	for (int i = 0; i < lm; i++)
	{
		ItemPointer indextid = &indextids[i];
		bool		found;

		if (!ItemPointerIsValid(indextid))
			break;

		tidhash_insert(v->tids, *indextid, &found);

		if (!found)
			unvisited[(*unvisitedLength)++].indextid = *indextid;
	}
}

/*
 * Algorithm 2 from paper
 */
List *
HnswSearchLayer(char *base, HnswQuery * q, List *ep, int ef, int lc, Relation index, HnswSupport * support, int m, int dimensions, bool inserting, HnswElement skipElement, visited_hash * v, pairingheap **discarded, bool initVisited, int64 *tuples, int patience)
{
	List	   *w = NIL;
	pairingheap *C = pairingheap_allocate(CompareNearestCandidates, NULL);
	pairingheap *W = pairingheap_allocate(CompareFurthestCandidates, NULL);
	int			wlen = 0;
	visited_hash vh;
	ListCell   *lc2;
	HnswNeighborArray *localNeighborhood = NULL;
	Size		neighborhoodSize = 0;
	int			lm = HnswGetLayerM(m, lc);
	HnswUnvisited *unvisited = palloc(lm * sizeof(HnswUnvisited));
	int			unvisitedLength;
	bool		inMemory = index == NULL;
	int			patience_limit = patience > 0 ? patience : HNSW_SEARCH_PATIENCE;
	int			steps_without_improvement = 0;
	int			effectiveDimensions = dimensions;
	int			dimBlocks = 0;
	uint64		*queryBq = NULL;
	uint64		*neighborBq = NULL;
	int			bqSkipThreshold = 0;

	if (v == NULL)
	{
		v = &vh;
		initVisited = true;
	}

	if (initVisited)
	{
		InitVisited(base, v, inMemory, ef, m);

		if (discarded != NULL)
			*discarded = pairingheap_allocate(CompareNearestDiscardedCandidates, NULL);
	}

	/* Create local memory for neighborhood if needed */
	if (inMemory)
	{
		neighborhoodSize = HNSW_NEIGHBOR_ARRAY_SIZE(lm);
		localNeighborhood = palloc(neighborhoodSize);
	}
	else
	{
		int			dim = HnswGetDatumDim(q->value, support);

		if (effectiveDimensions <= 0)
			effectiveDimensions = dim;
		else if (dim > 0)
			effectiveDimensions = Min(effectiveDimensions, dim);

		dimBlocks = HnswBqNumBlocks(effectiveDimensions);

		/* Only apply BQ filtering on higher-dimensional spaces to avoid recall loss on tiny dims */
		if (dimBlocks > 0 && effectiveDimensions >= 16)
		{
			queryBq = palloc(sizeof(uint64) * dimBlocks);
			neighborBq = palloc(sizeof(uint64) * (Size) dimBlocks * lm);
			bqSkipThreshold = (int) (effectiveDimensions * 0.4);

			HnswVectorToBinarySignature(support, q->value, effectiveDimensions, queryBq, dimBlocks);
		}
		else
		{
			dimBlocks = 0;
		}
	}

	/* Add entry points to v, C, and W */
	foreach(lc2, ep)
	{
		HnswSearchCandidate *sc = (HnswSearchCandidate *) lfirst(lc2);
		bool		found;

		if (initVisited)
		{
			AddToVisited(base, v, sc->element, inMemory, &found);

			/* OK to count elements instead of tuples */
			if (tuples != NULL)
				(*tuples)++;
		}

		pairingheap_add(C, &sc->c_node);
		pairingheap_add(W, &sc->w_node);

		/*
		 * Do not count elements being deleted towards ef when vacuuming. It
		 * would be ideal to do this for inserts as well, but this could
		 * affect insert performance.
		 */
		if (CountElement(skipElement, HnswPtrAccess(base, sc->element)))
			wlen++;
	}

	while (!pairingheap_is_empty(C))
	{
		HnswSearchCandidate *c = HnswGetSearchCandidate(c_node, pairingheap_remove_first(C));
		HnswSearchCandidate *f = HnswGetSearchCandidate(w_node, pairingheap_first(W));
		HnswElement cElement;
		bool		result_updated = false;

		if (c->distance > f->distance)
			break;

		/* Patience-based early stopping: exit if stuck in local optimum */
		if (steps_without_improvement >= patience_limit)
			break;

		cElement = HnswPtrAccess(base, c->element);

		if (inMemory)
			HnswLoadUnvisitedFromMemory(base, cElement, unvisited, &unvisitedLength, v, lc, localNeighborhood, neighborhoodSize);
		else
			HnswLoadUnvisitedFromDisk(cElement, unvisited, neighborBq, dimBlocks, &unvisitedLength, v, index, m, lm, lc);

		/* OK to count elements instead of tuples */
		if (tuples != NULL)
			(*tuples) += unvisitedLength;

		/* Pre-filter neighbors by Hamming threshold to avoid per-item checks */
		if (!inMemory && neighborBq != NULL && dimBlocks > 0)
		{
			int			filtered = 0;

			for (int i = 0; i < unvisitedLength; i++)
			{
				uint64 *srcCode = neighborBq + ((Size) i * dimBlocks);
				int			hdist = HnswHammingDistance(queryBq, srcCode, dimBlocks);

				if (hdist > bqSkipThreshold)
					continue;

				if (filtered != i)
				{
					unvisited[filtered] = unvisited[i];
					memcpy(neighborBq + ((Size) filtered * dimBlocks), srcCode, sizeof(uint64) * dimBlocks);
				}

				filtered++;
			}

			unvisitedLength = filtered;
		}

		for (int i = 0; i < unvisitedLength; i++)
		{
			HnswElement eElement;
			HnswSearchCandidate *e;
			double		eDistance;
			bool		alwaysAdd = wlen < ef;

			f = HnswGetSearchCandidate(w_node, pairingheap_first(W));

			if (inMemory)
			{
				eElement = unvisited[i].element;
				eDistance = GetElementDistance(base, eElement, q, support);
			}
			else
			{
				ItemPointer indextid = &unvisited[i].indextid;
				BlockNumber blkno = ItemPointerGetBlockNumber(indextid);
				OffsetNumber offno = ItemPointerGetOffsetNumber(indextid);

				/* Avoid any allocations if not adding */
				eElement = NULL;
				HnswLoadElementImpl(blkno, offno, &eDistance, q, index, support, inserting, alwaysAdd || discarded != NULL ? NULL : &f->distance, &eElement);

				if (eElement == NULL)
					continue;
			}

			if (eElement == NULL || !(eDistance < f->distance || alwaysAdd))
			{
				if (discarded != NULL)
				{
					/* Create a new candidate */
					e = HnswInitSearchCandidate(base, eElement, eDistance);
					pairingheap_add(*discarded, &e->w_node);
				}

				continue;
			}

			/* Make robust to issues */
			if (eElement->level < lc)
				continue;

			/* Create a new candidate */
			e = HnswInitSearchCandidate(base, eElement, eDistance);
			pairingheap_add(C, &e->c_node);
			pairingheap_add(W, &e->w_node);
			result_updated = true;

			/*
			 * Do not count elements being deleted towards ef when vacuuming.
			 * It would be ideal to do this for inserts as well, but this
			 * could affect insert performance.
			 */
			if (CountElement(skipElement, eElement))
			{
				wlen++;

				/* No need to decrement wlen */
				if (wlen > ef)
				{
					HnswSearchCandidate *d = HnswGetSearchCandidate(w_node, pairingheap_remove_first(W));

					if (discarded != NULL)
						pairingheap_add(*discarded, &d->w_node);
				}
			}
		}

		/* Update patience based on whether result set was updated */
		if (result_updated)
			steps_without_improvement = 0;
		else
			steps_without_improvement++;
	}

	/* Add each element of W to w */
	while (!pairingheap_is_empty(W))
	{
		HnswSearchCandidate *sc = HnswGetSearchCandidate(w_node, pairingheap_remove_first(W));

		w = lappend(w, sc);
	}

	return w;
}

/*
 * Compare candidate distances with pointer tie-breaker
 */
static int
CompareCandidateDistances(const ListCell *a, const ListCell *b)
{
	HnswCandidate *hca = lfirst(a);
	HnswCandidate *hcb = lfirst(b);

	if (hca->distance < hcb->distance)
		return 1;

	if (hca->distance > hcb->distance)
		return -1;

	if (HnswPtrPointer(hca->element) < HnswPtrPointer(hcb->element))
		return 1;

	if (HnswPtrPointer(hca->element) > HnswPtrPointer(hcb->element))
		return -1;

	return 0;
}

/*
 * Compare candidate distances with offset tie-breaker
 */
static int
CompareCandidateDistancesOffset(const ListCell *a, const ListCell *b)
{
	HnswCandidate *hca = lfirst(a);
	HnswCandidate *hcb = lfirst(b);

	if (hca->distance < hcb->distance)
		return 1;

	if (hca->distance > hcb->distance)
		return -1;

	if (HnswPtrOffset(hca->element) < HnswPtrOffset(hcb->element))
		return 1;

	if (HnswPtrOffset(hca->element) > HnswPtrOffset(hcb->element))
		return -1;

	return 0;
}

/*
 * Check if an element is closer to q than any element from R
 */
static bool
CheckElementCloser(char *base, HnswCandidate * e, List *r, HnswSupport * support)
{
	HnswElement eElement = HnswPtrAccess(base, e->element);
	Datum		eValue = HnswGetValue(base, eElement);
	ListCell   *lc2;

	foreach(lc2, r)
	{
		HnswCandidate *ri = lfirst(lc2);
		HnswElement riElement = HnswPtrAccess(base, ri->element);
		Datum		riValue = HnswGetValue(base, riElement);
		float		distance = HnswGetDistance(eValue, riValue, support);

		if (distance <= e->distance)
			return false;
	}

	return true;
}

/*
 * Algorithm 4 from paper
 */
static List *
SelectNeighbors(char *base, List *c, int lm, HnswSupport * support, bool *closerSet, HnswCandidate * newCandidate, HnswCandidate * *pruned, bool sortCandidates)
{
	List	   *r = NIL;
	List	   *w = list_copy(c);
	HnswCandidate **wd;
	int			wdlen = 0;
	int			wdoff = 0;
	bool		mustCalculate = !(*closerSet);
	List	   *added = NIL;
	bool		removedAny = false;

	if (list_length(w) <= lm)
		return w;

	wd = palloc(sizeof(HnswCandidate *) * list_length(w));

	/* Ensure order of candidates is deterministic for closer caching */
	if (sortCandidates)
	{
		if (base == NULL)
			list_sort(w, CompareCandidateDistances);
		else
			list_sort(w, CompareCandidateDistancesOffset);
	}

	while (list_length(w) > 0 && list_length(r) < lm)
	{
		/* Assumes w is already ordered desc */
		HnswCandidate *e = llast(w);

		w = list_delete_last(w);

		/* Use previous state of r and wd to skip work when possible */
		if (mustCalculate)
			e->closer = CheckElementCloser(base, e, r, support);
		else if (list_length(added) > 0)
		{
			/* Keep Valgrind happy for in-memory, parallel builds */
			if (base != NULL)
				VALGRIND_MAKE_MEM_DEFINED(&e->closer, 1);

			/*
			 * If the current candidate was closer, we only need to compare it
			 * with the other candidates that we have added.
			 */
			if (e->closer)
			{
				e->closer = CheckElementCloser(base, e, added, support);

				if (!e->closer)
					removedAny = true;
			}
			else
			{
				/*
				 * If we have removed any candidates from closer, a candidate
				 * that was not closer earlier might now be.
				 */
				if (removedAny)
				{
					e->closer = CheckElementCloser(base, e, r, support);
					if (e->closer)
						added = lappend(added, e);
				}
			}
		}
		else if (e == newCandidate)
		{
			e->closer = CheckElementCloser(base, e, r, support);
			if (e->closer)
				added = lappend(added, e);
		}

		/* Keep Valgrind happy for in-memory, parallel builds */
		if (base != NULL)
			VALGRIND_MAKE_MEM_DEFINED(&e->closer, 1);

		if (e->closer)
			r = lappend(r, e);
		else
			wd[wdlen++] = e;
	}

	/* Cached value can only be used in future if sorted deterministically */
	*closerSet = sortCandidates;

	/* Strict heuristic: Do not fill remaining slots with discarded candidates */

	/* Return pruned for update connections */
	if (pruned != NULL)
	{
		if (wdoff < wdlen)
			*pruned = wd[wdoff];
		else
			*pruned = linitial(w);
	}

	return r;
}

/*
 * Add connections
 */
static void
AddConnections(char *base, HnswElement element, List *neighbors, int lc)
{
	ListCell   *lc2;
	HnswNeighborArray *a = HnswGetNeighbors(base, element, lc);

	foreach(lc2, neighbors)
		a->items[a->length++] = *((HnswCandidate *) lfirst(lc2));
}

/*
 * Update connections
 */
void
HnswUpdateConnection(char *base, HnswNeighborArray * neighbors, HnswElement newElement, float distance, int lm, int *updateIdx, Relation index, HnswSupport * support)
{
	HnswCandidate newHc;

	HnswPtrStore(base, newHc.element, newElement);
	newHc.distance = distance;

	if (neighbors->length < lm)
	{
		neighbors->items[neighbors->length++] = newHc;

		/* Track update */
		if (updateIdx != NULL)
			*updateIdx = -2;
	}
	else
	{
		/* Shrink connections */
		List	   *c = NIL;
		HnswCandidate *pruned = NULL;

		/* Add candidates */
		for (int i = 0; i < neighbors->length; i++)
			c = lappend(c, &neighbors->items[i]);
		c = lappend(c, &newHc);

		SelectNeighbors(base, c, lm, support, &neighbors->closerSet, &newHc, &pruned, true);

		/* Should not happen */
		if (pruned == NULL)
			return;

		/* Find and replace the pruned element */
		for (int i = 0; i < neighbors->length; i++)
		{
			if (HnswPtrEqual(base, neighbors->items[i].element, pruned->element))
			{
				neighbors->items[i] = newHc;

				/* Track update */
				if (updateIdx != NULL)
					*updateIdx = i;

				break;
			}
		}
	}
}

/*
 * Remove elements being deleted or skipped
 */
static List *
RemoveElements(char *base, List *w, HnswElement skipElement)
{
	ListCell   *lc2;
	List	   *w2 = NIL;

	/* Ensure does not access heaptidsLength during in-memory build */
	pg_memory_barrier();

	foreach(lc2, w)
	{
		HnswCandidate *hc = (HnswCandidate *) lfirst(lc2);
		HnswElement hce = HnswPtrAccess(base, hc->element);

		/* Skip self for vacuuming update */
		if (skipElement != NULL && hce->blkno == skipElement->blkno && hce->offno == skipElement->offno)
			continue;

		if (hce->heaptidsLength != 0)
			w2 = lappend(w2, hc);
	}

	return w2;
}

/*
 * Precompute hash
 */
static void
PrecomputeHash(char *base, HnswElement element)
{
	HnswElementPtr ptr;

	HnswPtrStore(base, ptr, element);

	if (base == NULL)
		element->hash = hash_pointer((uintptr_t) HnswPtrPointer(ptr));
	else
		element->hash = hash_offset(HnswPtrOffset(ptr));
}

/*
 * Algorithm 1 from paper
 */
void
HnswFindElementNeighbors(char *base, HnswElement element, HnswElement entryPoint, Relation index, HnswSupport * support, int m, int dimensions, int efConstruction, bool existing, int patience)
{
	List	   *ep;
	List	   *w;
	int			level = element->level;
	int			entryLevel;
	HnswQuery	q;
	HnswElement skipElement = existing ? element : NULL;
	bool		inMemory = index == NULL;

	q.value = HnswGetValue(base, element);

	/* Precompute hash */
	if (inMemory)
		PrecomputeHash(base, element);

	/* No neighbors if no entry point */
	if (entryPoint == NULL)
		return;

	/* Get entry point and level */
	ep = list_make1(HnswEntryCandidate(base, entryPoint, &q, index, support, true));
	entryLevel = entryPoint->level;

	/* 1st phase: greedy search to insert level */
	for (int lc = entryLevel; lc >= level + 1; lc--)
	{
		w = HnswSearchLayer(base, &q, ep, 1, lc, index, support, m, dimensions, true, skipElement, NULL, NULL, true, NULL, patience);
		ep = w;
	}

	if (level > entryLevel)
		level = entryLevel;

	/* Add one for existing element */
	if (existing)
		efConstruction++;

	/* 2nd phase */
	for (int lc = level; lc >= 0; lc--)
	{
		int			lm = HnswGetLayerM(m, lc);
		List	   *neighbors;
		List	   *lw = NIL;
		ListCell   *lc2;

		w = HnswSearchLayer(base, &q, ep, efConstruction, lc, index, support, m, dimensions, true, skipElement, NULL, NULL, true, NULL, patience);

		/* Convert search candidates to candidates */
		foreach(lc2, w)
		{
			HnswSearchCandidate *sc = lfirst(lc2);
			HnswCandidate *hc = palloc(sizeof(HnswCandidate));

			hc->element = sc->element;
			hc->distance = sc->distance;

			lw = lappend(lw, hc);
		}

		/* Elements being deleted or skipped can help with search */
		/* but should be removed before selecting neighbors */
		if (!inMemory)
			lw = RemoveElements(base, lw, skipElement);

		/*
		 * Candidates are sorted, but not deterministically. Could set
		 * sortCandidates to true for in-memory builds to enable closer
		 * caching, but there does not seem to be a difference in performance.
		 */
		neighbors = SelectNeighbors(base, lw, lm, support, &HnswGetNeighbors(base, element, lc)->closerSet, NULL, NULL, false);

		AddConnections(base, element, neighbors, lc);

		ep = w;
	}
}

PGDLLEXPORT Datum l2_normalize(PG_FUNCTION_ARGS);
PGDLLEXPORT Datum halfvec_l2_normalize(PG_FUNCTION_ARGS);
PGDLLEXPORT Datum sparsevec_l2_normalize(PG_FUNCTION_ARGS);

static void
SparsevecCheckValue(Pointer v)
{
	SparseVector *vec = (SparseVector *) v;

	if (vec->nnz > HNSW_MAX_NNZ)
		ereport(ERROR,
				(errcode(ERRCODE_PROGRAM_LIMIT_EXCEEDED),
				 errmsg("sparsevec cannot have more than %d non-zero elements for hnsw index", HNSW_MAX_NNZ)));
}

/*
 * Get type info
 */
const		HnswTypeInfo *
HnswGetTypeInfo(Relation index)
{
	FmgrInfo   *procinfo = HnswOptionalProcInfo(index, HNSW_TYPE_INFO_PROC);

	if (procinfo == NULL)
	{
		static const HnswTypeInfo typeInfo = {
			.maxDimensions = HNSW_MAX_DIM,
			.normalize = l2_normalize,
			.checkValue = NULL
		};

		return (&typeInfo);
	}
	else
		return (const HnswTypeInfo *) DatumGetPointer(FunctionCall0Coll(procinfo, InvalidOid));
}

FUNCTION_PREFIX PG_FUNCTION_INFO_V1(hnsw_halfvec_support);
Datum
hnsw_halfvec_support(PG_FUNCTION_ARGS)
{
	static const HnswTypeInfo typeInfo = {
		.maxDimensions = HNSW_MAX_DIM * 2,
		.normalize = halfvec_l2_normalize,
		.checkValue = NULL
	};

	PG_RETURN_POINTER(&typeInfo);
}

FUNCTION_PREFIX PG_FUNCTION_INFO_V1(hnsw_bit_support);
Datum
hnsw_bit_support(PG_FUNCTION_ARGS)
{
	static const HnswTypeInfo typeInfo = {
		.maxDimensions = HNSW_MAX_DIM * 32,
		.normalize = NULL,
		.checkValue = NULL
	};

	PG_RETURN_POINTER(&typeInfo);
}

FUNCTION_PREFIX PG_FUNCTION_INFO_V1(hnsw_sparsevec_support);
Datum
hnsw_sparsevec_support(PG_FUNCTION_ARGS)
{
	static const HnswTypeInfo typeInfo = {
		.maxDimensions = SPARSEVEC_MAX_DIM,
		.normalize = sparsevec_l2_normalize,
		.checkValue = SparsevecCheckValue
	};

	PG_RETURN_POINTER(&typeInfo);
}
