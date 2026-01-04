#include "postgres.h"

#include <math.h>
#include <string.h>

#include "omp.h"
#include "hnswreorder.h"
#include "hnsw.h"
#include "storage/bufmgr.h"
#include "utils/memutils.h"
#include "utils/hsearch.h"
#include "fmgr.h"

/*
 * Rabbit Order Algorithm Implementation
 * 
 * Based on the SIGMOD 2016 paper, this implementation uses modularity-based
 * hierarchical clustering to reorder vertices for improved cache locality.
 * 
 * Key differences from Gorder:
 * - O(N log N) complexity vs O(N * d^2)
 * - Community-based macro grouping vs sibling-based micro scoring
 * - Single pass merge vs sliding window updates
 */

/* Edge comparison function for qsort - sort by target vertex */
static int
CompareEdgesByTarget(const void *a, const void *b)
{
	const RabbitEdge *ea = (const RabbitEdge *) a;
	const RabbitEdge *eb = (const RabbitEdge *) b;
	
	if (ea->target < eb->target)
		return -1;
	if (ea->target > eb->target)
		return 1;
	return 0;
}

/* Vertex-degree pair for sorting */
typedef struct VertexDegree
{
	uint32_t	vertex;
	int			degree;
} VertexDegree;

/* Comparison function for sorting by degree ascending */
static int
CompareByDegreeAsc(const void *a, const void *b)
{
	const VertexDegree *va = (const VertexDegree *) a;
	const VertexDegree *vb = (const VertexDegree *) b;
	
	return va->degree - vb->degree;
}

/*
 * InitRabbitContext - Initialize Rabbit Order reordering context
 */
GorderContext *
InitRabbitContext(HnswBuildState *buildstate)
{
	GorderContext *ctx;
	HnswElement element;
	int			count = 0;
	int			i;

	ctx = (GorderContext *) palloc0(sizeof(GorderContext));
	ctx->buildstate = buildstate;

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

	/* Allocate shared arrays */
	ctx->vertices = (GorderVertex *) palloc0(sizeof(GorderVertex) * count);
	ctx->ordering = (int *) palloc(sizeof(int) * count);
	ctx->orderingSize = 0;

	/* Allocate Rabbit Order specific arrays */
	ctx->coms = (uint32_t *) palloc(sizeof(uint32_t) * count);
	ctx->vs = (RabbitVertex *) palloc0(sizeof(RabbitVertex) * count);
	ctx->edges = (RabbitEdge **) palloc0(sizeof(RabbitEdge *) * count);
	ctx->edgeCounts = (int *) palloc0(sizeof(int) * count);
	ctx->edgeCapacities = (int *) palloc0(sizeof(int) * count);
	ctx->sortedVertices = (uint32_t *) palloc(sizeof(uint32_t) * count);
	
	/* Initialize tops array with reasonable capacity */
	ctx->topsCapacity = (count / 10) + 100;  /* Heuristic: ~10% become top-level */
	ctx->tops = (uint32_t *) palloc(sizeof(uint32_t) * ctx->topsCapacity);
	ctx->numTops = 0;

	/* Initialize community mapping: each vertex is its own community */
	for (i = 0; i < count; i++)
	{
		ctx->coms[i] = (uint32_t) i;
		ctx->vs[i].child = VMAX;
		ctx->vs[i].sibling = VMAX;
		ctx->vs[i].united_child = VMAX;
	}

	elog(DEBUG1, "Rabbit Order: Initializing with %d vertices", count);

	return ctx;
}

/*
 * FreeRabbitContext - Free Rabbit Order context
 */
void
FreeRabbitContext(GorderContext *ctx)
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
			}
			pfree(ctx->vertices);
		}
		if (ctx->edges)
		{
			for (i = 0; i < ctx->numVertices; i++)
			{
				if (ctx->edges[i])
					pfree(ctx->edges[i]);
			}
			pfree(ctx->edges);
		}
		if (ctx->ordering)
			pfree(ctx->ordering);
		if (ctx->coms)
			pfree(ctx->coms);
		if (ctx->vs)
			pfree(ctx->vs);
		if (ctx->edgeCounts)
			pfree(ctx->edgeCounts);
		if (ctx->edgeCapacities)
			pfree(ctx->edgeCapacities);
		if (ctx->tops)
			pfree(ctx->tops);
		if (ctx->sortedVertices)
			pfree(ctx->sortedVertices);
		pfree(ctx);
	}
}

/*
 * ExtractGraphStructure - Build graph from HNSW in-memory structure for Rabbit Order
 * 
 * Extract layer 0 connectivity and build edge lists.
 * Unlike Gorder, we don't need in-neighbor lists - just edge lists with weights.
 */
void
ExtractGraphStructure(GorderContext *ctx)
{
	HnswBuildState *buildstate = ctx->buildstate;
	char	   *base = buildstate->hnswarea;
	HnswElement element;
	int			idx = 0;
	int			i, j;
	double		totalWeight = 0.0;
	HTAB	   *elementToIdx;
	HASHCTL		hashctl;
	
	typedef struct {
		HnswElement element;
		int			idx;
	} ElementIdxEntry;

	elog(DEBUG1, "Rabbit Order: Extracting graph structure from HNSW (layer 0)");

	/* Build element-to-index hash table for O(1) lookup */
	memset(&hashctl, 0, sizeof(hashctl));
	hashctl.keysize = sizeof(HnswElement);
	hashctl.entrysize = sizeof(ElementIdxEntry);
	hashctl.hcxt = CurrentMemoryContext;
	elementToIdx = hash_create("element_idx_map", ctx->numVertices,
							   &hashctl, HASH_ELEM | HASH_BLOBS | HASH_CONTEXT);

	/* First pass: Store elements, count neighbors, and pre-allocate edge arrays */
	for (element = HnswPtrAccess(base, buildstate->graph->head); 
		 element != NULL; 
		 element = HnswPtrAccess(base, element->next))
	{
		GorderVertex *v = &ctx->vertices[idx];
		HnswNeighborArray *neighbors;
		ElementIdxEntry *entry;
		bool		found;
		int			capacity;

		v->element = element;
		v->visited = false;
		v->newId = -1;

		/* Get layer 0 neighbors */
		neighbors = HnswGetNeighbors(base, element, 0);
		v->outDegree = neighbors->length;

		/* Allocate out-neighbors array for ApplyReordering compatibility */
		if (v->outDegree > 0)
		{
			v->outNeighbors = (int *) palloc(sizeof(int) * v->outDegree);
			for (i = 0; i < v->outDegree; i++)
				v->outNeighbors[i] = -1;  /* Placeholder */
			
			/* Pre-allocate edge array with capacity for this vertex */
			capacity = v->outDegree * 2;  /* Extra space for unite() */
			ctx->edges[idx] = (RabbitEdge *) palloc(sizeof(RabbitEdge) * capacity);
			ctx->edgeCapacities[idx] = capacity;
		}
		else
		{
			v->outNeighbors = NULL;
			ctx->edges[idx] = NULL;
			ctx->edgeCapacities[idx] = 0;
		}

		/* Insert element into hash table */
		entry = hash_search(elementToIdx, &element, HASH_ENTER, &found);
		entry->idx = idx;

		idx++;
	}

	/* Second pass: Resolve neighbor indices and build Rabbit edge lists (single-threaded for hash safety) */
	for (i = 0; i < ctx->numVertices; i++)
	{
		GorderVertex *v = &ctx->vertices[i];
		HnswNeighborArray *neighbors = HnswGetNeighbors(base, v->element, 0);
		float vertexStrength = 0.0f;
		int edgeCount = 0;
		RabbitEdge *edges = ctx->edges[i];

		for (j = 0; j < neighbors->length; j++)
		{
			HnswCandidate *neighbor = &neighbors->items[j];
			HnswElement neighborElement = HnswPtrAccess(base, neighbor->element);
			ElementIdxEntry *entry;

			entry = hash_search(elementToIdx, &neighborElement, HASH_FIND, NULL);

			if (entry != NULL)
			{
				/* Store resolved neighbor index */
				v->outNeighbors[j] = entry->idx;
				
				/* Add edge with weight 1.0 (unweighted HNSW) */
				if (edges != NULL)
				{
					edges[edgeCount].target = (uint32_t) entry->idx;
					edges[edgeCount].weight = 1.0f;
					edgeCount++;
				}
				vertexStrength += 1.0f;
			}
		}

		ctx->edgeCounts[i] = edgeCount;
		ctx->vs[i].str = vertexStrength;
		totalWeight += vertexStrength;
	}

	ctx->tot_wgt = totalWeight;

	/* Destroy hash table */
	hash_destroy(elementToIdx);

	elog(DEBUG1, "Rabbit Order: Graph extraction complete, total weight: %.0f", ctx->tot_wgt);
}

/*
 * TraceCom - Trace community representative with path compression
 * 
 * Returns the current community representative for vertex v.
 * Updates coms[v] for faster future lookups (path compression).
 */
uint32_t
TraceCom(uint32_t v, GorderContext *ctx)
{
	uint32_t com = v;
	
	/* Find root of community */
	while (ctx->coms[com] != com)
		com = ctx->coms[com];
	
	/* Path compression: update v's community pointer if changed */
	if (v != com && ctx->coms[v] != com)
		ctx->coms[v] = com;
	
	return com;
}

/*
 * CompactEdges - Merge duplicate edges (same target) by summing weights
 * 
 * Sorts edges by target and combines edges with same target.
 * Modifies edges array in place and updates count.
 */
void
CompactEdges(RabbitEdge *edges, int *count)
{
	int			n = *count;
	int			writeIdx = 0;
	int			i;

	if (n <= 1)
		return;

	/* Sort by target vertex */
	qsort(edges, n, sizeof(RabbitEdge), CompareEdgesByTarget);

	/* Merge consecutive edges with same target */
	for (i = 1; i < n; i++)
	{
		if (edges[i].target == edges[writeIdx].target)
		{
			/* Same target - accumulate weight */
			edges[writeIdx].weight += edges[i].weight;
		}
		else
		{
			/* Different target - move to next position */
			writeIdx++;
			if (writeIdx != i)
				edges[writeIdx] = edges[i];
		}
	}

	*count = writeIdx + 1;
}

/*
 * RabbitUnite - Aggregate edges of vertex v and all merged members
 * 
 * Collects edges from v and all vertices in its child/sibling chain,
 * maps targets to current community representatives, and compacts.
 * nbrCapacity is the maximum capacity of the nbrs buffer.
 */
void
RabbitUnite(uint32_t v, RabbitEdge *nbrs, int *nbrCount, int nbrCapacity, GorderContext *ctx)
{
	int			count = 0;
	int			i;
	uint32_t	w;
	int			compactThreshold = nbrCapacity / 2;  /* Compact when buffer is half full */

	/* Helper: add edges from vertex u */
	#define PUSH_EDGES(u) do { \
		RabbitEdge *srcEdges = ctx->edges[u]; \
		int srcCount = ctx->edgeCounts[u]; \
		for (i = 0; i < srcCount; i++) { \
			uint32_t targetCom = TraceCom(srcEdges[i].target, ctx); \
			/* Skip self-loops */ \
			if (targetCom != v) { \
				/* Check buffer capacity */ \
				if (count >= nbrCapacity - 1) { \
					CompactEdges(nbrs, &count); \
					if (count >= nbrCapacity - 1) { \
						elog(WARNING, "Rabbit Order: Buffer overflow prevented at vertex %u", v); \
						break; \
					} \
				} \
				nbrs[count].target = targetCom; \
				nbrs[count].weight = srcEdges[i].weight; \
				count++; \
			} \
		} \
		/* Periodic compaction to avoid buffer overflow */ \
		if (count >= compactThreshold) { \
			CompactEdges(nbrs, &count); \
		} \
	} while(0)

	/* Add edges from v itself */
	PUSH_EDGES(v);

	/* Add edges from all children in the merge tree */
	while (ctx->vs[v].united_child != ctx->vs[v].child)
	{
		uint32_t c = ctx->vs[v].child;
		
		/* Traverse sibling chain from child c */
		for (w = c; w != VMAX && w != ctx->vs[v].united_child; w = ctx->vs[w].sibling)
		{
			PUSH_EDGES(w);
		}
		
		/* Mark children as processed */
		ctx->vs[v].united_child = c;
	}

	#undef PUSH_EDGES

	/* Final compaction */
	CompactEdges(nbrs, &count);

	/* Update v's edge list with compacted result */
	if (count > ctx->edgeCapacities[v])
	{
		/* Need to reallocate */
		if (ctx->edges[v])
			pfree(ctx->edges[v]);
		ctx->edges[v] = (RabbitEdge *) palloc(sizeof(RabbitEdge) * count);
		ctx->edgeCapacities[v] = count;
	}
	memcpy(ctx->edges[v], nbrs, sizeof(RabbitEdge) * count);
	ctx->edgeCounts[v] = count;

	*nbrCount = count;
}

/*
 * RabbitFindBest - Find the neighbor that maximizes modularity gain
 * 
 * Modularity gain formula:
 *   ΔQ = e_uv - (str_v * str_u) / tot_wgt
 * 
 * Returns v itself if no neighbor improves modularity.
 */
uint32_t
RabbitFindBest(uint32_t v, double vstr, GorderContext *ctx)
{
	double		dmax = 0.0;
	uint32_t	best = v;
	RabbitEdge *edges = ctx->edges[v];
	int			edgeCount = ctx->edgeCounts[v];
	int			i;

	for (i = 0; i < edgeCount; i++)
	{
		uint32_t target = edges[i].target;
		float weight = edges[i].weight;
		double targetStr = (double) ctx->vs[target].str;
		double d;

		/* Skip if target is locked (str < 0) */
		if (targetStr < 0.0)
			continue;

		/* Modularity gain */
		d = (double) weight - (vstr * targetStr) / ctx->tot_wgt;

		if (d > dmax)
		{
			dmax = d;
			best = target;
		}
	}

	return best;
}

/*
 * RabbitMerge - Attempt to merge vertex v into its best neighbor
 * 
 * Returns:
 *   v    : v cannot be merged (no neighbor improves modularity) -> becomes top-level
 *   other: v was merged into the returned vertex
 * 
 * Single-threaded version: no CAS/atomic operations needed.
 */
uint32_t
RabbitMerge(uint32_t v, RabbitEdge *nbrs, int *nbrCount, int nbrCapacity, GorderContext *ctx)
{
	float		vstr;
	uint32_t	u;
	float		ustr;

	/* Aggregate edges of v and its merged members */
	RabbitUnite(v, nbrs, nbrCount, nbrCapacity, ctx);

	/* Lock v by making str negative */
	vstr = ctx->vs[v].str;
	ctx->vs[v].str = -1.0f;

	/* Check if new children were added after unite */
	if (ctx->vs[v].child != ctx->vs[v].united_child)
	{
		RabbitUnite(v, nbrs, nbrCount, nbrCapacity, ctx);
	}

	/* Find best merge target */
	u = RabbitFindBest(v, (double) vstr, ctx);

	if (u == v)
	{
		/* No beneficial merge - v becomes top-level */
		ctx->vs[v].str = vstr;  /* Unlock */
		return v;
	}

	/* Check if target is available (not locked) */
	ustr = ctx->vs[u].str;
	if (ustr < 0.0f)
	{
		/* Target is locked - rollback and return v as top-level */
		ctx->vs[v].str = vstr;
		return v;
	}

	/* Merge v into u */
	/* Set v's sibling to u's current child (will be processed in future unites) */
	ctx->vs[v].sibling = ctx->vs[u].child;

	/* Update u's strength and child pointer */
	ctx->vs[u].str = ustr + vstr;
	ctx->vs[u].child = v;

	/* Update community mapping */
	ctx->coms[v] = u;

	return u;
}

/*
 * RabbitAggregate - Main Rabbit Order aggregation loop
 * 
 * Sorts vertices by degree (ascending) and iteratively merges
 * each vertex into its best neighbor based on modularity gain.
 */
void
RabbitAggregate(GorderContext *ctx)
{
	VertexDegree *vertexDegrees;
	RabbitEdge	*nbrBuffer;
	int			nbrBufferSize;
	int			i;
	int			nbrCount;

	elog(DEBUG1, "Rabbit Order: Starting aggregation for %d vertices", ctx->numVertices);

	/* Allocate vertex-degree pairs for sorting */
	vertexDegrees = (VertexDegree *) palloc(sizeof(VertexDegree) * ctx->numVertices);

	/* Fill degree information with OpenMP parallel */
	#pragma omp parallel for schedule(static)
	for (i = 0; i < ctx->numVertices; i++)
	{
		vertexDegrees[i].vertex = (uint32_t) i;
		vertexDegrees[i].degree = ctx->edgeCounts[i];
	}

	/* Sort by degree ascending (low-degree vertices first) */
	qsort(vertexDegrees, ctx->numVertices, sizeof(VertexDegree), CompareByDegreeAsc);

	/* Copy sorted order */
	for (i = 0; i < ctx->numVertices; i++)
	{
		ctx->sortedVertices[i] = vertexDegrees[i].vertex;
	}

	pfree(vertexDegrees);

	/* Allocate neighbor buffer for unite operations */
	/* Size heuristic: increased to handle dense graphs and hub vertices */
	nbrBufferSize = ctx->numVertices * 10;  /* Generous buffer for aggregation */
	nbrBuffer = (RabbitEdge *) palloc(sizeof(RabbitEdge) * nbrBufferSize);

	/* Main merge loop */
	for (i = 0; i < ctx->numVertices; i++)
	{
		uint32_t v = ctx->sortedVertices[i];
		uint32_t u;

		/* Skip if already merged */
		if (ctx->coms[v] != v)
			continue;

		/* Skip if already locked (shouldn't happen in single-threaded) */
		if (ctx->vs[v].str < 0.0f)
			continue;

		/* Try to merge v into its best neighbor */
		u = RabbitMerge(v, nbrBuffer, &nbrCount, nbrBufferSize, ctx);

		if (u == v)
		{
			/* v becomes top-level community */
			if (ctx->numTops >= ctx->topsCapacity)
			{
				/* Expand tops array */
				ctx->topsCapacity *= 2;
				ctx->tops = (uint32_t *) repalloc(ctx->tops, 
												   sizeof(uint32_t) * ctx->topsCapacity);
			}
			ctx->tops[ctx->numTops++] = v;
		}

		/* Progress logging */
		if ((i + 1) % 50000 == 0)
		{
			elog(DEBUG1, "Rabbit Order: Processed %d / %d vertices (%.1f%%), %d top-level communities",
				 i + 1, ctx->numVertices,
				 100.0 * (i + 1) / ctx->numVertices,
				 ctx->numTops);
		}
	}

	pfree(nbrBuffer);

	elog(DEBUG1, "Rabbit Order: Aggregation complete, %d top-level communities", ctx->numTops);
}

/*
 * Helper: Add vertex and its lineal descendants to stack
 * 
 * Adds safety checks to prevent buffer overflow and invalid memory access.
 */
static void
AddDescendants(uint32_t v, uint32_t *stack, int *stackSize, int stackCapacity, GorderContext *ctx)
{
	int depth = 0;
	const int MAX_DEPTH = 10000;  /* Prevent infinite loops */
	
	while (v != VMAX)
	{
		/* Bounds check: prevent stack overflow */
		if (*stackSize >= stackCapacity)
		{
			elog(WARNING, "Rabbit Order: Stack overflow prevented in AddDescendants");
			break;
		}
		
		/* Validate vertex ID */
		if (v >= (uint32_t)ctx->numVertices)
		{
			elog(WARNING, "Rabbit Order: Invalid vertex ID %u in AddDescendants", v);
			break;
		}
		
		/* Depth check: prevent infinite loops from cycles */
		if (++depth > MAX_DEPTH)
		{
			elog(WARNING, "Rabbit Order: Max depth exceeded in AddDescendants, possible cycle");
			break;
		}
		
		stack[(*stackSize)++] = v;
		v = ctx->vs[v].child;
	}
}

/*
 * RabbitComputePerm - Generate final ordering from dendrogram
 * 
 * Uses DFS traversal of the merge tree to produce vertex ordering.
 * Vertices in the same community are placed contiguously.
 */
void
RabbitComputePerm(GorderContext *ctx)
{
	int		   *comOffsets;
	int		   *comSizes;
	uint32_t   *stack;
	int			stackSize;
	int			comId;
	int			i;
	int		   *vertexToCom;
	int		   *localPerm;
	int			stackCapacity;

	elog(DEBUG1, "Rabbit Order: Computing final permutation from %d top-level communities",
		 ctx->numTops);

	/* Edge case: no top-level communities */
	if (ctx->numTops == 0)
	{
		elog(WARNING, "Rabbit Order: No top-level communities found");
		return;
	}

	/* Allocate workspace */
	comOffsets = (int *) palloc0(sizeof(int) * (ctx->numTops + 1));
	comSizes = (int *) palloc0(sizeof(int) * ctx->numTops);
	vertexToCom = (int *) palloc(sizeof(int) * ctx->numVertices);
	localPerm = (int *) palloc(sizeof(int) * ctx->numVertices);
	/* Allocate larger stack: need space for both children and siblings */
	stack = (uint32_t *) palloc(sizeof(uint32_t) * ctx->numVertices * 2);
	stackCapacity = ctx->numVertices * 2;

	/* Process each top-level community */
	for (comId = 0; comId < ctx->numTops; comId++)
	{
		uint32_t top = ctx->tops[comId];
		int		 localId = 0;

		/* Validate top vertex ID */
		if (top >= (uint32_t)ctx->numVertices)
		{
			elog(WARNING, "Rabbit Order: Invalid top vertex %u, skipping", top);
			continue;
		}

		stackSize = 0;
		AddDescendants(top, stack, &stackSize, stackCapacity, ctx);

		while (stackSize > 0)
		{
			uint32_t v = stack[--stackSize];

			/* Validate vertex ID before array access */
			if (v >= (uint32_t)ctx->numVertices)
			{
				elog(WARNING, "Rabbit Order: Invalid vertex %u in stack, skipping", v);
				continue;
			}

			vertexToCom[v] = comId;
			localPerm[v] = localId++;

			/* Add siblings' descendants */
			if (ctx->vs[v].sibling != VMAX)
			{
				AddDescendants(ctx->vs[v].sibling, stack, &stackSize, stackCapacity, ctx);
			}
		}

		comSizes[comId] = localId;
	}

	/* Compute prefix sums for community offsets */
	comOffsets[0] = 0;
	for (i = 0; i < ctx->numTops; i++)
	{
		comOffsets[i + 1] = comOffsets[i] + comSizes[i];
	}

	/* Verify total count */
	if (comOffsets[ctx->numTops] != ctx->numVertices)
	{
		elog(WARNING, "Rabbit Order: Vertex count mismatch: %d vs %d",
			 comOffsets[ctx->numTops], ctx->numVertices);
	}

	/* Generate final ordering with global positions */
	#pragma omp parallel for schedule(static)
	for (i = 0; i < ctx->numVertices; i++)
	{
		int globalPos = comOffsets[vertexToCom[i]] + localPerm[i];
		ctx->ordering[globalPos] = i;
	}

	ctx->orderingSize = ctx->numVertices;

	/* Cleanup */
	pfree(comOffsets);
	pfree(comSizes);
	pfree(vertexToCom);
	pfree(localPerm);
	pfree(stack);

	elog(DEBUG1, "Rabbit Order: Permutation computation complete");
}

/*
 * ApplyReordering - Apply computed ordering to HNSW structure
 * 
 * Reorders the element linked list based on Rabbit Order ordering.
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

	elog(DEBUG1, "Rabbit Order: Applying reordering by rebuilding element linked list");

	/* Rebuild linked list in new order */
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

	elog(DEBUG1, "Rabbit Order: Linked list reordered, %d elements will be written in optimal order",
		 ctx->orderingSize);
}

/*
 * HnswGorderReorder - Main entry point for graph reordering
 * 
 * Uses Rabbit Order algorithm for O(N log N) community-based reordering.
 * Called from FlushPages() before CreateGraphPages().
 */
bool
HnswGorderReorder(HnswBuildState *buildstate)
{
	MemoryContext oldCtx;
	MemoryContext rabbitCtx;
	GorderContext *ctx;

#ifdef HNSW_DISABLE_GORDER
	{
		elog(DEBUG1, "Rabbit Order: Reordering disabled at compile time");
		return false;
	}
#endif

	/* Safety check: Only reorder if graph is in memory and not yet flushed */
	if (buildstate->graph->flushed)
	{
		elog(WARNING, "Rabbit Order: Cannot reorder already flushed graph");
		return false;
	}

	elog(DEBUG1, "Rabbit Order: Starting HNSW graph reordering");

	/* Create dedicated memory context for Rabbit Order */
	rabbitCtx = AllocSetContextCreate(
		CurrentMemoryContext,
		"Rabbit Order temporary context",
		ALLOCSET_DEFAULT_SIZES);

	/* Switch to Rabbit context */
	oldCtx = MemoryContextSwitchTo(rabbitCtx);

	PG_TRY();
	{
		/* Initialize context */
		ctx = InitRabbitContext(buildstate);

		if (ctx->numVertices == 0)
		{
			elog(DEBUG1, "Rabbit Order: No vertices to reorder");
			MemoryContextSwitchTo(oldCtx);
			MemoryContextDelete(rabbitCtx);
			return false;
		}

		/* Extract graph structure from HNSW */
		ExtractGraphStructure(ctx);

		/* Run Rabbit Order aggregation */
		RabbitAggregate(ctx);

		/* Compute final permutation from dendrogram */
		RabbitComputePerm(ctx);

		/* Apply reordering to HNSW structure */
		ApplyReordering(ctx);

		elog(DEBUG1, "Rabbit Order: Reordering completed successfully for %d vertices",
			 ctx->numVertices);
	}
	PG_CATCH();
	{
		elog(WARNING, "Rabbit Order: Reordering failed, falling back to original ordering");
		MemoryContextSwitchTo(oldCtx);
		MemoryContextDelete(rabbitCtx);
		PG_RE_THROW();
	}
	PG_END_TRY();

	/* Switch back and cleanup - all memory freed at once */
	MemoryContextSwitchTo(oldCtx);
	MemoryContextDelete(rabbitCtx);

	return true;
}
