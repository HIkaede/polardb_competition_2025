#include "postgres.h"

#include <math.h>
#include <string.h>

#include "hnswreorder.h"
#include "hnsw.h"
#include "storage/bufmgr.h"
#include "utils/memutils.h"
#include "utils/hsearch.h"
#include "fmgr.h"

#ifdef HNSW_SIMD_X86
#include <cpuid.h>

/* Global SIMD capability flags */
bool hnsw_has_avx2 = false;
bool hnsw_has_avx512 = false;
static bool hnsw_simd_initialized = false;

/*
 * HnswInitSimdCapabilities - Detect CPU SIMD capabilities at runtime
 * 
 * Uses CPUID to detect AVX2 and AVX-512F support.
 * This should be called once during extension initialization.
 */
void
HnswInitSimdCapabilities(void)
{
	unsigned int eax, ebx, ecx, edx;
	unsigned int max_level;

	if (hnsw_simd_initialized)
		return;

	hnsw_simd_initialized = true;

	/* Get max CPUID level */
	__cpuid(0, max_level, ebx, ecx, edx);

	if (max_level >= 7)
	{
		/* Check for AVX2 and AVX-512F */
		__cpuid_count(7, 0, eax, ebx, ecx, edx);

		/* AVX2: bit 5 of EBX */
		hnsw_has_avx2 = (ebx & (1 << 5)) != 0;

		/* AVX-512F: bit 16 of EBX */
		hnsw_has_avx512 = (ebx & (1 << 16)) != 0;
	}

	elog(DEBUG1, "HNSW SIMD capabilities: AVX2=%s, AVX512=%s",
		 hnsw_has_avx2 ? "yes" : "no",
		 hnsw_has_avx512 ? "yes" : "no");
}

#endif /* HNSW_SIMD_X86 */

/*
 * CreateUnitHeap - Create a bucket-based priority queue
 * 
 * Each bucket contains a doubly-linked list of vertices with the same score.
 * This allows O(1) increment/decrement operations instead of O(log N) for heap.
 */
UnitHeap *
CreateUnitHeap(int numNodes, int maxScore)
{
	UnitHeap   *heap;
	int			i;

	heap = (UnitHeap *) palloc0(sizeof(UnitHeap));
	heap->maxScore = maxScore;
	heap->currentMaxScore = 0;
	heap->numNodes = numNodes;

	/* Allocate buckets (one per possible score value) */
	heap->buckets = (UnitHeapNode **) palloc0(sizeof(UnitHeapNode *) * (maxScore + 1));

	/* Allocate all nodes */
	heap->nodes = (UnitHeapNode *) palloc0(sizeof(UnitHeapNode) * numNodes);

	/* Initialize nodes with score 0 in bucket 0 */
	for (i = 0; i < numNodes; i++)
	{
		heap->nodes[i].vertexId = i;
		heap->nodes[i].score = 0;
		heap->nodes[i].bucketIdx = 0;
		heap->nodes[i].prev = NULL;
		heap->nodes[i].next = heap->buckets[0];
		if (heap->buckets[0])
			heap->buckets[0]->prev = &heap->nodes[i];
		heap->buckets[0] = &heap->nodes[i];
	}

	return heap;
}

/*
 * FreeUnitHeap - Free Unit Heap memory
 */
void
FreeUnitHeap(UnitHeap *heap)
{
	if (heap)
	{
		if (heap->buckets)
			pfree(heap->buckets);
		if (heap->nodes)
			pfree(heap->nodes);
		pfree(heap);
	}
}

/*
 * UnitHeapIncrement - Increment vertex score by delta (typically 1 or 2)
 * 
 * Move the node from its current bucket to a higher bucket.
 * O(1) operation.
 */
void
UnitHeapIncrement(UnitHeap *heap, int vertexId, int delta)
{
	UnitHeapNode *node = &heap->nodes[vertexId];
	int			oldScore = node->score;
	int			newScore;
	int			oldBucket = node->bucketIdx;
	int			newBucket;

	/* Check if node was already removed from heap */
	if (oldBucket < 0)
		return;

	newScore = oldScore + delta;

	/* Sanity check */
	if (newScore > heap->maxScore)
		newScore = heap->maxScore;

	if (newScore == oldScore)
		return;

	newBucket = newScore;

	/* Remove from old bucket */
	if (node->prev)
		node->prev->next = node->next;
	else
		heap->buckets[oldBucket] = node->next;

	if (node->next)
		node->next->prev = node->prev;

	/* Insert into new bucket at head */
	node->score = newScore;
	node->bucketIdx = newBucket;
	node->prev = NULL;
	node->next = heap->buckets[newBucket];
	if (heap->buckets[newBucket])
		heap->buckets[newBucket]->prev = node;
	heap->buckets[newBucket] = node;

	/* Update max score tracker */
	if (newScore > heap->currentMaxScore)
		heap->currentMaxScore = newScore;
}

/*
 * UnitHeapDecrement - Decrement vertex score by delta
 * 
 * Move the node from its current bucket to a lower bucket.
 * O(1) operation.
 */
void
UnitHeapDecrement(UnitHeap *heap, int vertexId, int delta)
{
	UnitHeapNode *node = &heap->nodes[vertexId];
	int			oldScore = node->score;
	int			newScore;
	int			oldBucket = node->bucketIdx;
	int			newBucket;

	/* Check if node was already removed from heap */
	if (oldBucket < 0)
		return;

	newScore = oldScore - delta;

	/* Sanity check */
	if (newScore < 0)
		newScore = 0;

	if (newScore == oldScore)
		return;

	newBucket = newScore;

	/* Remove from old bucket */
	if (node->prev)
		node->prev->next = node->next;
	else
		heap->buckets[oldBucket] = node->next;

	if (node->next)
		node->next->prev = node->prev;

	/* Insert into new bucket at head */
	node->score = newScore;
	node->bucketIdx = newBucket;
	node->prev = NULL;
	node->next = heap->buckets[newBucket];
	if (heap->buckets[newBucket])
		heap->buckets[newBucket]->prev = node;
	heap->buckets[newBucket] = node;
}

/*
 * UnitHeapExtractMax - Extract vertex with maximum score
 * 
 * Returns vertex ID, or -1 if heap is empty.
 * Amortized O(1) operation.
 */
int
UnitHeapExtractMax(UnitHeap *heap)
{
	UnitHeapNode *node;
	int			vertexId;

	/* Find the highest non-empty bucket */
	while (heap->currentMaxScore >= 0 && heap->buckets[heap->currentMaxScore] == NULL)
		heap->currentMaxScore--;

	if (heap->currentMaxScore < 0)
		return -1;				/* Heap is empty */

	/* Extract from highest bucket */
	node = heap->buckets[heap->currentMaxScore];
	vertexId = node->vertexId;

	/* Remove from bucket */
	heap->buckets[heap->currentMaxScore] = node->next;
	if (node->next)
		node->next->prev = NULL;

	/* Mark as removed (score = -1) */
	node->score = -1;
	node->bucketIdx = -1;
	node->prev = NULL;
	node->next = NULL;

	return vertexId;
}

/*
 * UnitHeapRemove - Remove a vertex from the heap (mark as ordered)
 */
void
UnitHeapRemove(UnitHeap *heap, int vertexId)
{
	UnitHeapNode *node = &heap->nodes[vertexId];
	int			bucket = node->bucketIdx;

	if (bucket < 0)
		return;					/* Already removed */

	/* Remove from bucket */
	if (node->prev)
		node->prev->next = node->next;
	else
		heap->buckets[bucket] = node->next;

	if (node->next)
		node->next->prev = node->prev;

	/* Mark as removed */
	node->score = -1;
	node->bucketIdx = -1;
	node->prev = NULL;
	node->next = NULL;
}

/*
 * InitGorderContext - Initialize Gorder reordering context
 */
GorderContext *
InitGorderContext(HnswBuildState *buildstate, int windowSize)
{
	GorderContext *ctx;
	HnswElement element;
	int			count = 0;

	ctx = (GorderContext *) palloc0(sizeof(GorderContext));
	ctx->buildstate = buildstate;
	ctx->windowSize = windowSize;

	/* Count vertices in layer 0 */
	for (element = HnswPtrAccess(buildstate->hnswarea, buildstate->graph->head); 
		 element != NULL; 
		 element = HnswPtrAccess(buildstate->hnswarea, element->next))
	{
		count++;
	}

	ctx->numVertices = count;

	if (count == 0)
		return ctx;

	/* Allocate arrays */
	ctx->vertices = (GorderVertex *) palloc0(sizeof(GorderVertex) * count);
	ctx->ordering = (int *) palloc(sizeof(int) * count);
	ctx->window = (int *) palloc(sizeof(int) * (windowSize + 1));
	ctx->orderingSize = 0;
	ctx->windowHead = 0;

	/* Set hub threshold: sqrt(N) */
	ctx->hubThreshold = (int) (sqrt((double) count) * GORDER_HUB_THRESHOLD_FACTOR);

	elog(DEBUG1, "Gorder: Initializing with %d vertices, hub threshold: %d, window size: %d",
		 count, ctx->hubThreshold, windowSize);

	return ctx;
}

/*
 * FreeGorderContext - Free Gorder context
 */
void
FreeGorderContext(GorderContext *ctx)
{
	int			i;

	if (ctx)
	{
		if (ctx->vertices)
		{
			for (i = 0; i < ctx->numVertices; i++)
			{
				if (ctx->vertices[i].outNeighbors)
					pfree(ctx->vertices[i].outNeighbors);
				if (ctx->vertices[i].outDistances)
					pfree(ctx->vertices[i].outDistances);
				if (ctx->vertices[i].inNeighbors)
					pfree(ctx->vertices[i].inNeighbors);
			}
			pfree(ctx->vertices);
		}
		if (ctx->ordering)
			pfree(ctx->ordering);
		if (ctx->window)
			pfree(ctx->window);
		if (ctx->heap)
			FreeUnitHeap(ctx->heap);
		pfree(ctx);
	}
}

/*
 * ExtractGraphStructure - Build Gorder graph from HNSW in-memory structure
 * 
 * Extract layer 0 connectivity and build in/out neighbor lists.
 */
void
ExtractGraphStructure(GorderContext *ctx)
{
	HnswBuildState *buildstate = ctx->buildstate;
	char	   *base = buildstate->hnswarea;
	HnswElement element;
	int			idx = 0;
	int			i,
				j;
	int		   *inDegrees;
	int		  **inNeighborLists;
	int		   *inNeighborCounts;

	elog(DEBUG1, "Gorder: Extracting graph structure from HNSW (layer 0)");

	/* First pass: Store elements and extract out-neighbors */
	for (element = HnswPtrAccess(base, buildstate->graph->head); 
		 element != NULL; 
		 element = HnswPtrAccess(base, element->next))
	{
		GorderVertex *v = &ctx->vertices[idx];
		HnswNeighborArray *neighbors;

		v->element = element;
		v->visited = false;
		v->newId = -1;

		/* Get layer 0 neighbors (out-neighbors in directed graph view) */
		neighbors = HnswGetNeighbors(base, element, 0);

		v->outDegree = neighbors->length;
		if (v->outDegree > 0)
		{
			v->outNeighbors = (int *) palloc(sizeof(int) * v->outDegree);
			v->outDistances = (float *) palloc(sizeof(float) * v->outDegree);
			/* Store neighbor indices - we'll resolve them in second pass */
			for (i = 0; i < v->outDegree; i++)
			{
				v->outNeighbors[i] = -1;	/* Placeholder */
				v->outDistances[i] = 0.0f;
			}
		}
		else
		{
			v->outNeighbors = NULL;
			v->outDistances = NULL;
		}

		idx++;
	}

	/* Build element-to-index mapping for neighbor resolution */
	inDegrees = (int *) palloc0(sizeof(int) * ctx->numVertices);
	inNeighborLists = (int **) palloc0(sizeof(int *) * ctx->numVertices);
	inNeighborCounts = (int *) palloc0(sizeof(int) * ctx->numVertices);

	/* Build element-to-index hash table for O(1) lookup */
	{
		HTAB	   *elementToIdx;
		HASHCTL		hashctl;
		typedef struct {
			HnswElement element;
			int			idx;
		} ElementIdxEntry;

		memset(&hashctl, 0, sizeof(hashctl));
		hashctl.keysize = sizeof(HnswElement);
		hashctl.entrysize = sizeof(ElementIdxEntry);
		hashctl.hcxt = CurrentMemoryContext;
		elementToIdx = hash_create("element_idx_map", ctx->numVertices,
								   &hashctl, HASH_ELEM | HASH_BLOBS | HASH_CONTEXT);

		/* Insert all elements into hash table */
		for (i = 0; i < ctx->numVertices; i++)
		{
			ElementIdxEntry *entry;
			bool		found;

			entry = hash_search(elementToIdx, &ctx->vertices[i].element, HASH_ENTER, &found);
			entry->idx = i;
		}

		/* Second pass: Resolve neighbor indices using O(1) hash lookup */
		/* NOTE: NOT parallelized - hash_search is NOT thread-safe */
		for (i = 0; i < ctx->numVertices; i++)
		{
			GorderVertex *v = &ctx->vertices[i];
			HnswNeighborArray *neighbors = HnswGetNeighbors(base, v->element, 0);

			for (j = 0; j < neighbors->length; j++)
			{
				HnswCandidate *neighbor = &neighbors->items[j];
				HnswElement neighborElement = HnswPtrAccess(base, neighbor->element);
				ElementIdxEntry *entry;

				/* O(1) hash lookup instead of O(N) linear search */
				entry = hash_search(elementToIdx, &neighborElement, HASH_FIND, NULL);
				if (entry != NULL)
				{
					v->outNeighbors[j] = entry->idx;
					/* Store distance for RNG pruning */
					v->outDistances[j] = neighbor->distance;
					inDegrees[entry->idx]++;
				}
			}
		}

		/* Destroy hash table */
		hash_destroy(elementToIdx);
	}

	/* Allocate in-neighbor arrays */
	for (i = 0; i < ctx->numVertices; i++)
	{
		if (inDegrees[i] > 0)
			inNeighborLists[i] = (int *) palloc(sizeof(int) * inDegrees[i]);
	}

	/* Third pass: Fill in-neighbor arrays */
	/* Parallelize with atomic counters for thread safety */
	#pragma omp parallel for schedule(dynamic, 64) private(j) num_threads(72)
	for (i = 0; i < ctx->numVertices; i++)
	{
		GorderVertex *v = &ctx->vertices[i];

		for (j = 0; j < v->outDegree; j++)
		{
			int			neighborIdx = v->outNeighbors[j];

			if (neighborIdx >= 0)
			{
				int pos;
				/* Atomic fetch-and-add to get unique position */
				#pragma omp atomic capture
				pos = inNeighborCounts[neighborIdx]++;
				
				inNeighborLists[neighborIdx][pos] = i;
			}
		}
	}

	/* Copy in-neighbor arrays to vertices */
	for (i = 0; i < ctx->numVertices; i++)
	{
		ctx->vertices[i].inDegree = inDegrees[i];
		ctx->vertices[i].inNeighbors = inNeighborLists[i];
	}

	pfree(inDegrees);
	pfree(inNeighborLists);
	pfree(inNeighborCounts);

	elog(DEBUG1, "Gorder: Graph extraction complete");
}

/*
 * ApplyRNGPruning - Apply Relative Neighborhood Graph pruning to graph
 *
 * For each edge (u, v) with distance d_uv, check if there exists a 
 * witness node w such that:
 *   d(u, w) < d_uv AND d(w, v) < d_uv
 *
 * If such a witness exists, the edge is redundant and can be pruned.
 * This preserves the RNG property: only edges without a "shortcut" remain.
 *
 * After pruning, we rebuild the in-neighbor arrays to reflect the changes.
 */
void
ApplyRNGPruning(GorderContext *ctx)
{
	HnswBuildState *buildstate = ctx->buildstate;
	char	   *base = buildstate->hnswarea;
	HnswSupport *support = &buildstate->support;
	int			totalPruned = 0;
	int			i, j, k;
	int		   *newInDegrees;
	int		  **newInNeighborLists;
	int		   *newInNeighborCounts;

	elog(DEBUG1, "Gorder: Applying RNG pruning to graph");

	/* NOTE: This loop is NOT parallelized because FunctionCall2Coll is not thread-safe */
	for (i = 0; i < ctx->numVertices; i++)
	{
		GorderVertex *u = &ctx->vertices[i];

		/* For each neighbor v of u */
		for (j = 0; j < u->outDegree; j++)
		{
			int vIdx = u->outNeighbors[j];
			float d_uv;
			bool hasWitness = false;

			if (vIdx < 0)
				continue;  /* Already pruned or invalid */

			d_uv = u->outDistances[j];

			/* Check all other neighbors w of u as potential witnesses */
			for (k = 0; k < u->outDegree; k++)
			{
				int wIdx = u->outNeighbors[k];
				float d_uw, d_wv;
				GorderVertex *w;
				Datum wValue, vValue;

				if (k == j || wIdx < 0)
					continue;

				d_uw = u->outDistances[k];

				/* First check: d(u,w) < d(u,v) */
				if (d_uw >= d_uv)
					continue;

				/* Now compute d(w,v) using the distance function */
				w = &ctx->vertices[wIdx];
				wValue = HnswGetValue(base, w->element);
				vValue = HnswGetValue(base, ctx->vertices[vIdx].element);

				d_wv = DatumGetFloat8(FunctionCall2Coll(support->procinfo,
														support->collation,
														wValue, vValue));

				/* Second check: d(w,v) < d(u,v) */
				if (d_wv < d_uv)
				{
					hasWitness = true;
					break;
				}
			}

			/* If witness found, prune this edge */
			if (hasWitness)
			{
				u->outNeighbors[j] = -1;
				totalPruned++;
			}
		}
	}

	elog(DEBUG1, "Gorder: RNG pruning removed %d edges", totalPruned);

	/* Rebuild in-neighbor arrays after pruning */
	newInDegrees = (int *) palloc0(sizeof(int) * ctx->numVertices);
	newInNeighborLists = (int **) palloc0(sizeof(int *) * ctx->numVertices);
	newInNeighborCounts = (int *) palloc0(sizeof(int) * ctx->numVertices);

	/* First pass: count new in-degrees */
	for (i = 0; i < ctx->numVertices; i++)
	{
		GorderVertex *v = &ctx->vertices[i];
		for (j = 0; j < v->outDegree; j++)
		{
			int neighborIdx = v->outNeighbors[j];
			if (neighborIdx >= 0)
				newInDegrees[neighborIdx]++;
		}
	}

	/* Allocate new in-neighbor arrays */
	for (i = 0; i < ctx->numVertices; i++)
	{
		/* Free old in-neighbor array */
		if (ctx->vertices[i].inNeighbors)
			pfree(ctx->vertices[i].inNeighbors);

		if (newInDegrees[i] > 0)
			newInNeighborLists[i] = (int *) palloc(sizeof(int) * newInDegrees[i]);
		else
			newInNeighborLists[i] = NULL;
	}

	/* Second pass: fill new in-neighbor arrays */
	for (i = 0; i < ctx->numVertices; i++)
	{
		GorderVertex *v = &ctx->vertices[i];
		for (j = 0; j < v->outDegree; j++)
		{
			int neighborIdx = v->outNeighbors[j];
			if (neighborIdx >= 0)
			{
				int pos = newInNeighborCounts[neighborIdx]++;
				newInNeighborLists[neighborIdx][pos] = i;
			}
		}
	}

	/* Update vertices with new in-neighbor data */
	for (i = 0; i < ctx->numVertices; i++)
	{
		ctx->vertices[i].inDegree = newInDegrees[i];
		ctx->vertices[i].inNeighbors = newInNeighborLists[i];
	}

	pfree(newInDegrees);
	pfree(newInNeighborLists);
	pfree(newInNeighborCounts);

	elog(DEBUG1, "Gorder: In-neighbor arrays rebuilt after RNG pruning");
}

/*
 * ComputeIntersectionCountScalar - Scalar fallback for intersection counting
 * 
 * Simple O(n*m) nested loop. Used when arrays are small or SIMD unavailable.
 */
int
ComputeIntersectionCountScalar(const int *arr1, int len1, const int *arr2, int len2)
{
	int count = 0;
	int i, j;

	for (i = 0; i < len1; i++)
	{
		for (j = 0; j < len2; j++)
		{
			if (arr1[i] == arr2[j])
			{
				count++;
				break;
			}
		}
	}

	return count;
}

#ifdef HNSW_SIMD_X86

/*
 * ComputeIntersectionCountAVX2 - AVX2 optimized intersection counting
 * 
 * Uses 256-bit SIMD to compare 8 integers in parallel.
 * For each element in arr1, broadcast it and compare against 8 elements of arr2.
 */
int
ComputeIntersectionCountAVX2(const int *arr1, int len1, const int *arr2, int len2)
{
	int count = 0;
	int i, j;

	/* Fall back to scalar for very small arrays */
	if (len2 < 8)
		return ComputeIntersectionCountScalar(arr1, len1, arr2, len2);

	for (i = 0; i < len1; i++)
	{
		int target = arr1[i];
		bool found = false;

		/* Broadcast target value to all 8 lanes */
		__m256i target_vec = _mm256_set1_epi32(target);

		/* Process arr2 in chunks of 8 */
		for (j = 0; j <= len2 - 8; j += 8)
		{
			/* Load 8 integers from arr2 */
			__m256i arr2_vec = _mm256_loadu_si256((const __m256i *)(arr2 + j));

			/* Compare for equality: result has 0xFFFFFFFF where equal */
			__m256i cmp_result = _mm256_cmpeq_epi32(target_vec, arr2_vec);

			/* Check if any lane matched */
			int mask = _mm256_movemask_ps(_mm256_castsi256_ps(cmp_result));
			if (mask != 0)
			{
				found = true;
				break;
			}
		}

		/* Handle remaining elements with scalar comparison */
		if (!found)
		{
			for (; j < len2; j++)
			{
				if (target == arr2[j])
				{
					found = true;
					break;
				}
			}
		}

		if (found)
			count++;
	}

	return count;
}

/*
 * ComputeIntersectionCountAVX512 - AVX-512 optimized intersection counting
 * 
 * Uses 512-bit SIMD to compare 16 integers in parallel.
 * Provides even better throughput on supported CPUs.
 */
int
ComputeIntersectionCountAVX512(const int *arr1, int len1, const int *arr2, int len2)
{
	int count = 0;
	int i, j;

	/* Fall back to AVX2 for smaller arrays or non-AVX512 fallback */
	if (len2 < 16)
		return ComputeIntersectionCountAVX2(arr1, len1, arr2, len2);

	for (i = 0; i < len1; i++)
	{
		int target = arr1[i];
		bool found = false;

		/* Broadcast target value to all 16 lanes */
		__m512i target_vec = _mm512_set1_epi32(target);

		/* Process arr2 in chunks of 16 */
		for (j = 0; j <= len2 - 16; j += 16)
		{
			/* Load 16 integers from arr2 */
			__m512i arr2_vec = _mm512_loadu_si512((const __m512i *)(arr2 + j));

			/* Compare for equality: result is a 16-bit mask */
			__mmask16 cmp_result = _mm512_cmpeq_epi32_mask(target_vec, arr2_vec);

			/* Check if any lane matched */
			if (cmp_result != 0)
			{
				found = true;
				break;
			}
		}

		/* Handle remaining elements with AVX2 or scalar */
		if (!found && j < len2)
		{
			int remaining = len2 - j;

			/* Use AVX2 for remaining 8+ elements */
			if (remaining >= 8)
			{
				__m256i target_vec256 = _mm256_set1_epi32(target);
				__m256i arr2_vec = _mm256_loadu_si256((const __m256i *)(arr2 + j));
				__m256i cmp_result = _mm256_cmpeq_epi32(target_vec256, arr2_vec);
				int mask = _mm256_movemask_ps(_mm256_castsi256_ps(cmp_result));
				if (mask != 0)
					found = true;
				j += 8;
			}

			/* Scalar fallback for final elements */
			if (!found)
			{
				for (; j < len2; j++)
				{
					if (target == arr2[j])
					{
						found = true;
						break;
					}
				}
			}
		}

		if (found)
			count++;
	}

	return count;
}

/*
 * ComputeIntersectionCountSIMD - Dispatcher for SIMD intersection counting
 * 
 * Selects the best available implementation based on CPU capabilities.
 */
int
ComputeIntersectionCountSIMD(const int *arr1, int len1, const int *arr2, int len2)
{
	/* Ensure SIMD capabilities are initialized */
	if (!hnsw_simd_initialized)
		HnswInitSimdCapabilities();

	/* Select best available implementation */
	if (hnsw_has_avx512)
		return ComputeIntersectionCountAVX512(arr1, len1, arr2, len2);
	else if (hnsw_has_avx2)
		return ComputeIntersectionCountAVX2(arr1, len1, arr2, len2);
	else
		return ComputeIntersectionCountScalar(arr1, len1, arr2, len2);
}

#endif /* HNSW_SIMD_X86 */

/*
 * ComputeSiblingScore - Compute sibling score between two vertices
 * 
 * S_s(u, v) = |N_in(u) ∩ N_in(v)|
 * 
 * Returns the number of common in-neighbors.
 * Uses SIMD optimization when available for arrays larger than threshold.
 */
int
ComputeSiblingScore(GorderContext *ctx, int u, int v)
{
	GorderVertex *vu = &ctx->vertices[u];
	GorderVertex *vv = &ctx->vertices[v];

	/* Empty arrays have no intersection */
	if (vu->inDegree == 0 || vv->inDegree == 0)
		return 0;

#ifdef HNSW_SIMD_X86
	/* Use SIMD for larger arrays (threshold: 8 elements for AVX2) */
	if (vu->inDegree >= 4 || vv->inDegree >= 8)
		return ComputeIntersectionCountSIMD(vu->inNeighbors, vu->inDegree,
											vv->inNeighbors, vv->inDegree);
#endif

	/* Scalar fallback for small arrays or non-x86 platforms */
	return ComputeIntersectionCountScalar(vu->inNeighbors, vu->inDegree,
										  vv->inNeighbors, vv->inDegree);
}

/*
 * ComputeNeighborScore - Compute neighbor score between two vertices
 * 
 * S_n(u, v) = 2 if mutual edge, 1 if single directed edge, 0 otherwise
 */
int
ComputeNeighborScore(GorderContext *ctx, int u, int v)
{
	GorderVertex *vu = &ctx->vertices[u];
	GorderVertex *vv = &ctx->vertices[v];
	bool		uToV = false;
	bool		vToU = false;
	int			i;

	/* Check if u -> v */
	for (i = 0; i < vu->outDegree; i++)
	{
		if (vu->outNeighbors[i] == v)
		{
			uToV = true;
			break;
		}
	}

	/* Check if v -> u */
	for (i = 0; i < vv->outDegree; i++)
	{
		if (vv->outNeighbors[i] == u)
		{
			vToU = true;
			break;
		}
	}

	if (uToV && vToU)
		return 2;				/* Mutual edge */
	else if (uToV || vToU)
		return 1;				/* Single directed edge */
	else
		return 0;
}

/*
 * UpdateScoresForVertex - Update scores when vertex enters/leaves window
 * 
 * operation: +1 when entering window, -1 when leaving window
 * 
 * This is the critical performance bottleneck. We optimize by:
 * 1. Using Unit Heap for O(1) score updates
 * 2. Filtering hub vertices (degree > sqrt(N)) to avoid O(N^2) explosion
 * 3. Only updating unvisited vertices
 */
void
UpdateScoresForVertex(GorderContext *ctx, int centerIdx, int operation)
{
	GorderVertex *center = &ctx->vertices[centerIdx];
	int			i,
				j;
	int			neighborIdx,
				siblingIdx;
	int			score;
	int			parentIdx;
	bool		isMutual;
	int			k;
	GorderVertex *parent;

	/* 1. Update Neighbor Scores (S_n) */
	/* 1a. For out-neighbors (and mutual) */
	for (i = 0; i < center->outDegree; i++)
	{
		neighborIdx = center->outNeighbors[i];
		if (neighborIdx >= 0 && !ctx->vertices[neighborIdx].visited)
		{
			score = ComputeNeighborScore(ctx, centerIdx, neighborIdx);
			if (operation > 0)
				UnitHeapIncrement(ctx->heap, neighborIdx, score);
			else
				UnitHeapDecrement(ctx->heap, neighborIdx, score);
		}
	}

	/* 1b. For in-neighbors (parents) that are NOT out-neighbors (to avoid double counting) */
	for (i = 0; i < center->inDegree; i++)
	{
		parentIdx = center->inNeighbors[i];

		if (parentIdx >= 0 && !ctx->vertices[parentIdx].visited)
		{
			/* Check if mutual (already handled in 1a) */
			isMutual = false;

			/* 
			 * We iterate outNeighbors to check because it's usually small (M).
			 * If this proves slow, we could use a visited flag or bitset,
			 * but for typical HNSW usage M is small (16-64).
			 */
			for (k = 0; k < center->outDegree; k++)
			{
				if (center->outNeighbors[k] == parentIdx)
				{
					isMutual = true;
					break;
				}
			}

			if (!isMutual)
			{
				/* Single directed edge parent -> center. Score is 1. */
				if (operation > 0)
					UnitHeapIncrement(ctx->heap, parentIdx, 1);
				else
					UnitHeapDecrement(ctx->heap, parentIdx, 1);
			}
		}
	}

	/* 2. Update Sibling Scores (S_s) */
	/* For each in-neighbor (parent) of center */
	for (i = 0; i < center->inDegree; i++)
	{
		parentIdx = center->inNeighbors[i];
		parent = &ctx->vertices[parentIdx];

		/* Hub filtering: Skip super-hub parents */
		if (parent->outDegree > ctx->hubThreshold)
		{
			continue;
		}

		/* For each sibling (other out-neighbor of parent) */
		for (j = 0; j < parent->outDegree; j++)
		{
			siblingIdx = parent->outNeighbors[j];

			if (siblingIdx != centerIdx && siblingIdx >= 0 &&
				!ctx->vertices[siblingIdx].visited)
			{
				/* Add +1 for each shared parent */
				if (operation > 0)
					UnitHeapIncrement(ctx->heap, siblingIdx, 1);
				else
					UnitHeapDecrement(ctx->heap, siblingIdx, 1);
			}
		}
	}
}

/*
 * ComputeGorderOrdering - Execute the Gorder algorithm
 * 
 * Greedy algorithm with sliding window:
 * 1. Start with highest degree vertex
 * 2. Maintain window of W most recent vertices
 * 3. At each step, select unvisited vertex with highest score relative to window
 * 4. Update scores as window slides
 */
void
ComputeGorderOrdering(GorderContext *ctx)
{
	int			i;
	int			startVertex = 0;
	int			maxDegree = -1;
	int			currentVertex;
	int			windowSize = 0;

	elog(DEBUG1, "Gorder: Computing ordering with window size %d", ctx->windowSize);

	/* Initialize heap */
	ctx->heap = CreateUnitHeap(ctx->numVertices, GORDER_MAX_SCORE);

	/* Find starting vertex: highest degree vertex */
	for (i = 0; i < ctx->numVertices; i++)
	{
		int			degree = ctx->vertices[i].outDegree + ctx->vertices[i].inDegree;

		if (degree > maxDegree)
		{
			maxDegree = degree;
			startVertex = i;
		}
	}

	/* Bootstrap: Add start vertex to ordering */
	ctx->vertices[startVertex].visited = true;
	ctx->ordering[ctx->orderingSize++] = startVertex;
	ctx->window[windowSize++] = startVertex;
	UnitHeapRemove(ctx->heap, startVertex);

	/* Apply initial influence */
	UpdateScoresForVertex(ctx, startVertex, +1);

	elog(DEBUG1, "Gorder: Started with vertex %d (degree %d)", startVertex, maxDegree);

	/* Main greedy loop */
	while (ctx->orderingSize < ctx->numVertices)
	{
		/* Maintain window constraint */
		if (windowSize >= ctx->windowSize)
		{
			int			leavingVertex = ctx->window[ctx->windowHead];

			/* Remove influence of leaving vertex */
			UpdateScoresForVertex(ctx, leavingVertex, -1);

			ctx->windowHead = (ctx->windowHead + 1) % ctx->windowSize;
			windowSize--;
		}

		/* Select best candidate */
		currentVertex = UnitHeapExtractMax(ctx->heap);

		/* Handle disconnected components: jump to unvisited vertex */
		if (currentVertex < 0)
		{
			/* Find first unvisited vertex */
			for (i = 0; i < ctx->numVertices; i++)
			{
				if (!ctx->vertices[i].visited)
				{
					currentVertex = i;
					UnitHeapRemove(ctx->heap, currentVertex);
					elog(DEBUG1, "Gorder: Jumping to disconnected component at vertex %d", i);
					break;
				}
			}

			if (currentVertex < 0)
				break;			/* Should not happen */
		}

		/* Commit selection */
		ctx->vertices[currentVertex].visited = true;
		ctx->ordering[ctx->orderingSize++] = currentVertex;
		ctx->window[(ctx->windowHead + windowSize) % ctx->windowSize] = currentVertex;
		windowSize++;

		/* Apply influence of new vertex */
		UpdateScoresForVertex(ctx, currentVertex, +1);

		/* Progress logging */
		if (ctx->orderingSize % 10000 == 0)
		{
			elog(DEBUG1, "Gorder: Processed %d / %d vertices (%.1f%%)",
				 ctx->orderingSize, ctx->numVertices,
				 100.0 * ctx->orderingSize / ctx->numVertices);
		}
	}

	elog(DEBUG1, "Gorder: Ordering computation complete");
}

/*
 * ApplyReordering - Apply computed ordering to HNSW structure
 * 
 * Reorders the element linked list based on Gorder ordering.
 * This happens BEFORE CreateGraphPages(), so elements will be written
 * to disk in the optimal order for cache locality.
 */
void
ApplyReordering(GorderContext *ctx)
{
	HnswBuildState *buildstate = ctx->buildstate;
	char	   *base = buildstate->hnswarea;
	int			i;
	int			lastIdx;
	int			firstIdx;
	HnswElement lastElem;
	HnswElement firstElem;

	elog(DEBUG1, "Gorder: Applying reordering by rebuilding element linked list");

	/* Rebuild linked list in Gorder order */
	for (i = 0; i < ctx->orderingSize - 1; i++)
	{
		int			currentIdx = ctx->ordering[i];
		int			nextIdx = ctx->ordering[i + 1];
		
		HnswElement currentElem = ctx->vertices[currentIdx].element;
		HnswElement nextElem = ctx->vertices[nextIdx].element;
		
		/* Link current element to next element */
		HnswPtrStore(base, currentElem->next, nextElem);
	}
	
	/* Last element points to NULL */
	lastIdx = ctx->ordering[ctx->orderingSize - 1];
	lastElem = ctx->vertices[lastIdx].element;
	HnswPtrStore(base, lastElem->next, (HnswElement) NULL);
	
	/* Update graph head to point to first element in reordered list */
	firstIdx = ctx->ordering[0];
	firstElem = ctx->vertices[firstIdx].element;
	HnswPtrStore(base, buildstate->graph->head, firstElem);

	elog(DEBUG1, "Gorder: Linked list reordered, %d elements will be written in optimal order",
		 ctx->orderingSize);
}

/*
 * HnswGorderReorder - Main entry point for Gorder reordering
 * 
 * Called from FlushPages() after CreateGraphPages() but before WriteNeighborTuples().
 */
bool
HnswGorderReorder(HnswBuildState *buildstate)
{
	GorderContext *ctx;
	int			windowSize;

	/* Get window size from index options */
	windowSize = HnswGetGorderWindowSize(buildstate->index);

	/* Gorder reordering is always enabled (compile-time decision) */
#ifdef HNSW_SIMD_X86
	/* Initialize SIMD capabilities immediately */
	HnswInitSimdCapabilities();
#endif
#ifdef HNSW_DISABLE_GORDER
	{
		elog(DEBUG1, "Gorder: Reordering disabled at compile time");
		return false;
	}
#endif

	/* Safety check: Only reorder if graph is in memory and not yet flushed */
	if (buildstate->graph->flushed)
	{
		elog(WARNING, "Gorder: Cannot reorder already flushed graph");
		return false;
	}

	elog(DEBUG1, "Gorder: Starting HNSW graph reordering with window size %d", windowSize);

	/* Initialize context */
	ctx = InitGorderContext(buildstate, windowSize);

	if (ctx->numVertices == 0)
	{
		elog(DEBUG1, "Gorder: No vertices to reorder");
		FreeGorderContext(ctx);
		return false;
	}

	/* Extract graph structure from HNSW */
	PG_TRY();
	{
		ExtractGraphStructure(ctx);

		/* Apply RNG pruning to remove redundant edges before Gorder */
		ApplyRNGPruning(ctx);

		/* Compute Gorder ordering */
		ComputeGorderOrdering(ctx);

		/* Apply reordering to HNSW structure */
		ApplyReordering(ctx);

		elog(DEBUG1, "Gorder: Reordering completed successfully for %d vertices",
			 ctx->numVertices);
	}
	PG_CATCH();
	{
		elog(WARNING, "Gorder: Reordering failed, falling back to original ordering");
		FreeGorderContext(ctx);
		PG_RE_THROW();
	}
	PG_END_TRY();

	/* Cleanup */
	FreeGorderContext(ctx);

	return true;
}
