/*-------------------------------------------------------------------------
 *
 * pqutils.h
 *	  Product Quantization utilities for HNSW index
 *
 * Based on HNSW-Flash implementation
 *
 *-------------------------------------------------------------------------
 */

#ifndef PQUTILS_H
#define PQUTILS_H

#include "postgres.h"
#include "access/genam.h"
#include "vector.h"
#include "halfvec.h"
#include <stdint.h>

/* PQ Parameters */
#define PQ_DEFAULT_SUBVECTOR_NUM	16		/* Number of subvectors */
#define PQ_DEFAULT_CLUSTER_NUM		16		/* Number of clusters per subvector (4-bit) */
#define PQ_MAX_SUBVECTOR_NUM		64
#define PQ_MAX_CLUSTER_NUM			256
#define PQ_KMEANS_ITERATIONS		12		/* K-means iteration count */
#define PQ_SAMPLE_NUM				100000	/* Sample size for k-means */

/* ADSampling (Adaptive Dimension Sampling) parameters */
#define PQ_ADSAMPLING_EPSILON		2.1f	/* Tolerance parameter for early termination */
#define PQ_ADSAMPLING_CHECK_INTERVAL	2	/* Check every N subvectors */

/* Calculate number of bytes needed to store PQ codes */
/* Each subvector uses 4 bits (for 16 clusters), so 2 subvectors per byte */
#define VECTOR_PQ_CODE_BYTES(subvectorNum)	(((subvectorNum) + 1) / 2)

/* PQ SIMD Batch Size - controls index reordering for shuffle instructions */
#ifdef __AVX2__
#define PQ_BATCH					2		/* AVX2: process 2 subvectors per shuffle */
#define PQ_VECTORS_PER_BLOCK		16		/* AVX2: process 16 neighbors simultaneously */
#else
#define PQ_BATCH					1		/* Scalar: no reordering */
#define PQ_VECTORS_PER_BLOCK		1		/* Scalar: process 1 neighbor at a time */
#endif

/* PQ Encoding Format Versions */
#define PQ_ENCODING_STANDARD		1		/* Standard sequential 4-bit packing */
#define PQ_ENCODING_SHUFFLE			2		/* Shuffle-optimized batch reordered packing */

/* 
 * PQ Codebook structure
 * Stores k-means centroids for each subvector
 * Layout: [subvector_0: cluster_0...cluster_k] [subvector_1: cluster_0...cluster_k] ...
 */
typedef struct PQCodebook
{
	int32		vl_len_;		/* varlena header */
	int16		dim;			/* original vector dimension */
	int16		subvectorNum;	/* number of subvectors */
	int16		clusterNum;		/* clusters per subvector */
	int16		subvectorDim;	/* dimension per subvector (dim / subvectorNum) */
	float		centroids[FLEXIBLE_ARRAY_MEMBER];  /* centroids data */
} PQCodebook;

#define PQ_CODEBOOK_SIZE(dim, subvec_num, cluster_num) \
	(offsetof(PQCodebook, centroids) + sizeof(float) * (dim) * (cluster_num))

/*
 * PQ Distance Table structure
 * Precomputed distances from query to all centroids
 * Layout: [subvector_0: dist_to_cluster_0...dist_to_cluster_k] ...
 * 
 * Supports both float and quantized uint8 storage for memory efficiency.
 * When useQuantized is true, the data array stores uint8 values (cast appropriately).
 * When useQuantized is false, the data array stores float values.
 */
typedef struct PQDistTable
{
	int16		subvectorNum;
	int16		clusterNum;
	bool		useQuantized;		/* true if using quantized distances */
	float		qmin;				/* minimum distance value for dequantization */
	float		qscale;				/* scale factor: (qmax - qmin) / 255 */
	/* Flexible array - interpretation depends on useQuantized flag */
	/* Cast to (uint8*) if useQuantized, (float*) otherwise */
	char		data[FLEXIBLE_ARRAY_MEMBER];
}			PQDistTable;

#define PQ_DIST_TABLE_SIZE(subvec_num, cluster_num) \
	(offsetof(PQDistTable, data) + sizeof(float) * (subvec_num) * (cluster_num))

#define PQ_DIST_TABLE_SIZE_QUANTIZED(subvec_num, cluster_num) \
	(offsetof(PQDistTable, data) + sizeof(uint8) * (subvec_num) * (cluster_num))

/* Accessor macros for type-safe data access */
#define PQ_DIST_TABLE_FLOAT_PTR(distTable) ((float*)(distTable)->data)
#define PQ_DIST_TABLE_UINT8_PTR(distTable) ((uint8*)(distTable)->data)

/*
 * PQ Encoded Vector structure
 * Each byte stores 2 cluster indices (4-bit each) when clusterNum=16
 * 
 * Note: The 'unused' field is repurposed to store encoding format:
 * - subvectorNum (legacy): For backward compatibility detection
 * - PQ_ENCODING_STANDARD (1): Standard sequential 4-bit packing
 * - PQ_ENCODING_SHUFFLE (2): Shuffle-optimized batch reordered packing
 */
typedef struct VectorPQ
{
	int32		vl_len_;		/* varlena header */
	int16		dim;			/* original dimension */
	int16		unused;			/* encoding format or subvectorNum (for compatibility) */
	uint8		codes[FLEXIBLE_ARRAY_MEMBER];  /* cluster indices */
}			VectorPQ;

/* For backward compatibility: access subvectorNum through unused field */
#define PQ_GET_SUBVECTOR_NUM(pq)	((pq)->unused)
#define PQ_SET_ENCODING(pq, enc)	((pq)->unused = (enc))
#define PQ_GET_ENCODING(pq)			((pq)->unused)

/* Size calculation: for 16 clusters, 2 indices per byte */
#define VECTOR_PQ_SIZE(subvec_num) \
	(offsetof(VectorPQ, codes) + ((subvec_num) + 1) / 2)

/* Helper macro for shuffle encoding index reordering */
#define PQ_SHUFFLE_INDEX(i, batch) \
	(((i) / ((batch) << 1) * (batch)) + (i) % (batch))

/* Extract cluster indices from packed bytes */
#define PQ_GET_HIGH_NIBBLE(x) (((x) >> 4) & 0x0F)
#define PQ_GET_LOW_NIBBLE(x) ((x) & 0x0F)
#define PQ_PACK_NIBBLES(high, low) ((((high) & 0x0F) << 4) | ((low) & 0x0F))

/*
 * PQ Build State - used during index construction
 */
typedef struct PQBuildState
{
	int			dim;				/* vector dimension */
	int			subvectorNum;		/* number of subvectors */
	int			clusterNum;			/* clusters per subvector */
	int			subvectorDim;		/* dimension per subvector */
	PQCodebook *codebook;			/* trained codebook */
	float	   *sampleVectors;		/* sampled vectors for k-means */
	int			sampleCount;		/* number of samples */
}			PQBuildState;

/*
 * PQ Scan State - used during index scan
 */
typedef struct PQScanState
{
	PQCodebook *codebook;			/* loaded codebook */
	PQDistTable *distTable;			/* precomputed distance table */
	float	   *queryVector;		/* original query vector for rerank */
	int			dim;
	bool		needRerank;			/* whether to rerank results */
}			PQScanState;

/*
 * PQ SDC Table - precomputed distances between cluster centroids
 * Used for Symmetric Distance Computation
 * Layout: [subvec_0: [c0-c0, c0-c1, ..., c0-ck, c1-c0, ...]] [subvec_1: ...] ...
 */
typedef struct PQSDCTable
{
	int32		vl_len_;			/* varlena header */
	int16		subvectorNum;
	int16		clusterNum;
	float		qmin;				/* SQ quantization min value */
	float		qmax;				/* SQ quantization range */
	uint8		distances[FLEXIBLE_ARRAY_MEMBER];  /* [subvecNum * clusterNum * clusterNum] */
}			PQSDCTable;

#define PQ_SDC_TABLE_SIZE(subvec_num, cluster_num) \
	(offsetof(PQSDCTable, distances) + sizeof(uint8) * (subvec_num) * (cluster_num) * (cluster_num))

/* Codebook functions */
extern PQCodebook *PQGenerateCodebook(float *samples, int sampleCount, int dim,
									  int subvectorNum, int clusterNum);
extern BlockNumber PQSaveCodebook(Relation index, PQCodebook *codebook, bool building);
extern PQCodebook *PQLoadCodebook(Relation index);

/* Encoding functions */
extern VectorPQ *PQEncodeVector(Vector *v, PQCodebook *codebook);
extern VectorPQ *PQEncodeHalfVector(HalfVector *v, PQCodebook *codebook);

/* Distance table functions */
extern PQDistTable *PQComputeDistTable(Vector *query, PQCodebook *codebook, bool useQuantized);
extern PQDistTable *PQComputeDistTableHalfVec(HalfVector *query, PQCodebook *codebook, bool useQuantized);

/* Distance computation */
extern float PQL2SquaredDistance(VectorPQ *a, PQDistTable *distTable);
extern float PQL2SquaredDistancePQ(VectorPQ *a, VectorPQ *b, PQCodebook *codebook);
extern float PQSDCDistance(VectorPQ *a, VectorPQ *b, PQSDCTable *sdcTable);

/* SDC Table functions */
extern PQSDCTable *PQGenerateSDCTable(PQCodebook *codebook);
extern BlockNumber PQSaveSDCTable(Relation index, PQSDCTable *sdcTable, bool building);
extern PQSDCTable *PQLoadSDCTable(Relation index, BlockNumber blkno);

/* Rerank functions */
extern float PQRerankL2Distance(VectorPQ *pq, Vector *originalQuery, 
								PQCodebook *codebook);

/* ADSampling distance computation with early termination */
extern float PQL2SquaredDistanceADSampling(VectorPQ *a, PQDistTable *distTable, 
										   float lowerBound);
extern void PQInitADSamplingRatio(float *ratioArray, int subvectorNum);

/* PQLINK_CALC: Batch distance computation for multiple neighbors */
extern void PQL2SquaredDistanceBatch(float *distOut, PQDistTable *distTable,
									 uint8 *neighborCodes, int neighborCount,
									 int pqCodeBytes);

/* Utility functions */
extern void PQInit(void);
extern int PQGetSubvectorNum(int dim);
extern int PQGetEncodedSize(int subvectorNum);

#endif							/* PQUTILS_H */
