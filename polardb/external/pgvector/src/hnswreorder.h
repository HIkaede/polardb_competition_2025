#ifndef HNSWREORDER_H
#define HNSWREORDER_H

#include "hnsw.h"

/* SIMD support detection and configuration */
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#define HNSW_SIMD_X86
#include <immintrin.h>

/* CPU feature detection flags */
extern bool hnsw_has_avx2;
extern bool hnsw_has_avx512;

/* Initialize SIMD capability detection (call once at startup) */
void HnswInitSimdCapabilities(void);

/* SIMD-optimized neighbor intersection functions */
int ComputeIntersectionCountSIMD(const int *arr1, int len1, const int *arr2, int len2);
int ComputeIntersectionCountAVX2(const int *arr1, int len1, const int *arr2, int len2);
int ComputeIntersectionCountAVX512(const int *arr1, int len1, const int *arr2, int len2);

#endif /* HNSW_SIMD_X86 */

/*
 * Gorder Algorithm Implementation for HNSW Graph Reordering
 * 
 * This module implements the Gorder (Graph Ordering) algorithm from SIGMOD 2016
 * to optimize cache locality in HNSW indexes by reordering vertices based on 
 * sibling and neighbor relationships.
 * 
 * Key Concepts:
 * - Sibling Score: Number of common in-neighbors between two vertices
 * - Neighbor Score: Direct connectivity between vertices (1 or 2 for mutual edges)
 * - Sliding Window: Recent vertices in the ordering (cache simulation)
 * - Unit Heap: O(1) priority queue for score updates
 */

/* Configuration parameters */
#define GORDER_DEFAULT_WINDOW_SIZE 5
#define GORDER_HUB_THRESHOLD_FACTOR 1.0  /* sqrt(N) threshold for hub filtering */
#define GORDER_MAX_SCORE 1000000  /* Maximum score for Unit Heap buckets */


/*
 * Unit Heap Node - represents a vertex in the priority queue
 * Organized in doubly-linked lists per score bucket for O(1) operations
 */
typedef struct UnitHeapNode
{
	int vertexId;                    /* Index in the vertex array */
	int score;                       /* Current accumulated score */
	struct UnitHeapNode *prev;       /* Previous node in same bucket */
	struct UnitHeapNode *next;       /* Next node in same bucket */
	int bucketIdx;                   /* Current bucket index */
} UnitHeapNode;

/*
 * Unit Heap - bucket-based priority queue
 * Each bucket contains vertices with the same score
 */
typedef struct UnitHeap
{
	UnitHeapNode **buckets;          /* Array of bucket heads */
	int maxScore;                    /* Maximum score value */
	int currentMaxScore;             /* Current highest non-empty bucket */
	UnitHeapNode *nodes;             /* Array of all nodes */
	int numNodes;                    /* Total number of nodes */
} UnitHeap;

/*
 * Gorder Graph Representation
 * Extracted from HNSW in-memory structure
 */
typedef struct GorderVertex
{
	HnswElement element;             /* Original HNSW element */
	int *outNeighbors;               /* Array of out-neighbor indices */
	float *outDistances;             /* Array of distances to out-neighbors (for RNG pruning) */
	int outDegree;                   /* Number of out-neighbors */
	int *inNeighbors;                /* Array of in-neighbor indices */
	int inDegree;                    /* Number of in-neighbors */
	bool visited;                    /* Used during traversal */
	int newId;                       /* New ID after reordering (-1 if not assigned) */
} GorderVertex;

/*
 * Gorder Context - state during reordering
 */
typedef struct GorderContext
{
	GorderVertex *vertices;          /* Array of vertices */
	int numVertices;                 /* Total vertices */
	int *ordering;                   /* Output ordering (vertex indices) */
	int orderingSize;                /* Current size of ordering */
	int *window;                     /* Sliding window (vertex indices) */
	int windowSize;                  /* Window size (W parameter) */
	int windowHead;                  /* Current window head position */
	UnitHeap *heap;                  /* Priority queue */
	int hubThreshold;                /* Degree threshold for hub filtering */
	HnswBuildState *buildstate;      /* Original build state */
} GorderContext;

/*
 * Main Gorder reordering function
 * 
 * Reorders HNSW elements in buildstate to optimize cache locality.
 * Only operates on layer 0 (base layer with most edges).
 * 
 * Returns: true on success, false on failure
 */
bool HnswGorderReorder(HnswBuildState *buildstate);

/*
 * Unit Heap operations
 */
UnitHeap *CreateUnitHeap(int numNodes, int maxScore);
void FreeUnitHeap(UnitHeap *heap);
void UnitHeapIncrement(UnitHeap *heap, int vertexId, int delta);
void UnitHeapDecrement(UnitHeap *heap, int vertexId, int delta);
int UnitHeapExtractMax(UnitHeap *heap);
void UnitHeapRemove(UnitHeap *heap, int vertexId);

/*
 * Gorder algorithm components
 */
GorderContext *InitGorderContext(HnswBuildState *buildstate, int windowSize);
void FreeGorderContext(GorderContext *ctx);
void ExtractGraphStructure(GorderContext *ctx);
void ApplyRNGPruning(GorderContext *ctx);
void ComputeGorderOrdering(GorderContext *ctx);
void ApplyReordering(GorderContext *ctx);
int ComputeSiblingScore(GorderContext *ctx, int u, int v);
int ComputeNeighborScore(GorderContext *ctx, int u, int v);
int ComputeNeighborScore(GorderContext *ctx, int u, int v);
void UpdateScoresForVertex(GorderContext *ctx, int vertexIdx, int operation);

/* Scalar fallback for intersection computation */
int ComputeIntersectionCountScalar(const int *arr1, int len1, const int *arr2, int len2);

#endif   /* HNSWREORDER_H */
