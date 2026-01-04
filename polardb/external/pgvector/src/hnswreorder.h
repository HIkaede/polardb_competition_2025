#ifndef HNSWREORDER_H
#define HNSWREORDER_H

#include "hnsw.h"

#include <stdint.h>

/*
 * Rabbit Order Algorithm Implementation for HNSW Graph Reordering
 * 
 * This module implements the Rabbit Order algorithm from SIGMOD 2016
 * to optimize cache locality in HNSW indexes by community-based vertex reordering.
 * 
 * Key Concepts:
 * - Modularity Optimization: Merge vertices that maximize modularity gain
 * - Hierarchical Clustering: Build a dendrogram by iterative merging
 * - DFS Traversal: Generate final ordering from dendrogram traversal
 * 
 * Compared to Gorder:
 * - Near-linear time complexity O(N log N) vs O(N * d^2)
 * - Better scalability for large graphs (10M+ vertices)
 * - Macro-level community detection vs micro-level sibling scoring
 */

/* Configuration parameters */
#define RABBIT_DEFAULT_WINDOW_SIZE 5    /* Keep for compatibility */
#define GORDER_DEFAULT_WINDOW_SIZE RABBIT_DEFAULT_WINDOW_SIZE  /* Backward compatibility */

/* Invalid vertex ID marker */
#define VMAX UINT32_MAX

/*
 * Rabbit Order Edge - (target vertex, edge weight)
 */
typedef struct RabbitEdge
{
	uint32_t	target;              /* Target vertex index */
	float		weight;              /* Edge weight (1.0 for unweighted HNSW) */
} RabbitEdge;

/*
 * Rabbit Order Vertex - vertex attributes for community detection
 */
typedef struct RabbitVertex
{
	float		str;                 /* Community strength (sum of member weighted degrees) */
	uint32_t	child;               /* Last vertex merged into this community */
	uint32_t	sibling;             /* Next sibling in merge tree */
	uint32_t	united_child;        /* Marker for already-processed children in unite() */
} RabbitVertex;

/*
 * Gorder Vertex - extracted HNSW graph vertex
 * (Kept for compatibility with ApplyReordering)
 */
typedef struct GorderVertex
{
	HnswElement element;             /* Original HNSW element */
	int		   *outNeighbors;        /* Array of out-neighbor indices */
	int			outDegree;           /* Number of out-neighbors */
	bool		visited;             /* Used during traversal (unused in Rabbit) */
	int			newId;               /* New ID after reordering (-1 if not assigned) */
} GorderVertex;

/*
 * Gorder Context - state during reordering (now uses Rabbit Order algorithm)
 */
typedef struct GorderContext
{
	/* HNSW graph data (shared) */
	GorderVertex *vertices;          /* Array of vertices with HNSW elements */
	int			numVertices;         /* Total vertices */
	int		   *ordering;            /* Output ordering (vertex indices) */
	int			orderingSize;        /* Current size of ordering */
	HnswBuildState *buildstate;      /* Original build state */

	/* Rabbit Order specific data */
	uint32_t   *coms;                /* Vertex -> Community representative mapping */
	RabbitVertex *vs;                /* Rabbit vertex attributes */
	RabbitEdge **edges;              /* Dynamic adjacency lists */
	int		   *edgeCounts;          /* Edge count per vertex */
	int		   *edgeCapacities;      /* Edge array capacity per vertex */
	double		tot_wgt;             /* Total edge weight in graph */
	uint32_t   *tops;                /* Top-level community vertices */
	int			numTops;             /* Number of top-level communities */
	int			topsCapacity;        /* Capacity of tops array */

	/* Sorting workspace */
	uint32_t   *sortedVertices;      /* Vertices sorted by degree */
} GorderContext;

/*
 * Main reordering function (keeps name for compatibility)
 * 
 * Reorders HNSW elements in buildstate to optimize cache locality.
 * Uses Rabbit Order algorithm instead of Gorder.
 * Only operates on layer 0 (base layer with most edges).
 * 
 * Returns: true on success, false on failure
 */
bool HnswGorderReorder(HnswBuildState *buildstate);

/*
 * Rabbit Order algorithm components
 */
GorderContext *InitRabbitContext(HnswBuildState *buildstate);
void FreeRabbitContext(GorderContext *ctx);
void ExtractGraphStructure(GorderContext *ctx);
uint32_t TraceCom(uint32_t v, GorderContext *ctx);
void CompactEdges(RabbitEdge *edges, int *count);
void RabbitUnite(uint32_t v, RabbitEdge *nbrs, int *nbrCount, int nbrCapacity, GorderContext *ctx);
uint32_t RabbitFindBest(uint32_t v, double vstr, GorderContext *ctx);
uint32_t RabbitMerge(uint32_t v, RabbitEdge *nbrs, int *nbrCount, int nbrCapacity, GorderContext *ctx);
void RabbitAggregate(GorderContext *ctx);
void RabbitComputePerm(GorderContext *ctx);
void ApplyReordering(GorderContext *ctx);

#endif   /* HNSWREORDER_H */
