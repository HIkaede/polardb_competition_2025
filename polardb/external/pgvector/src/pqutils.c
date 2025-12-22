/*-------------------------------------------------------------------------
 *
 * pqutils.c
 *	  Product Quantization utilities for HNSW index
 *
 * Based on HNSW-Flash implementation
 *
 *-------------------------------------------------------------------------
 */


#include "postgres.h"
#include "pqutils.h"
#include "hnsw.h"
#include "vector.h"
#include "halfvec.h"
#include "halfutils.h"
#include "storage/bufmgr.h"
#include "access/generic_xlog.h"
#include "utils/memutils.h"
#include <math.h>
#include <string.h>
#include <float.h>

/* SIMD intrinsics for AVX2 optimization */
#ifdef __x86_64__
#include <immintrin.h>
#endif

/*
 * Initialize PQ module
 */
void
PQInit(void)
{
	/* Nothing to initialize for now */
}

/*
 * Get optimal number of subvectors for a given dimension
 */
int
PQGetSubvectorNum(int dim)
{
	/* Use 16 subvectors by default, ensure dimension is divisible */
	int subvecNum = PQ_DEFAULT_SUBVECTOR_NUM;
	
	/* Adjust if dimension is not divisible */
	while (subvecNum > 1 && dim % subvecNum != 0)
		subvecNum--;
	
	return subvecNum;
}

/*
 * Get encoded size in bytes
 */
int
PQGetEncodedSize(int subvectorNum)
{
	/* For 16 clusters (4-bit), 2 indices per byte */
	return (subvectorNum + 1) / 2;
}

/*
 * Compute L2 squared distance between two float vectors
 */
static float
ComputeL2Squared(const float *a, const float *b, int dim)
{
	float		result = 0.0f;
	
	for (int i = 0; i < dim; i++)
	{
		float		diff = a[i] - b[i];
		result += diff * diff;
	}
	
	return result;
}

/*
 * K-means clustering on a set of vectors
 * Returns cluster centroids
 */
static float *
KMeansClustering(float *data, int numVectors, int dim, int numClusters, int maxIterations)
{
	float	   *centroids;
	float	   *newCentroids;
	int		   *clusterCounts;
	int		   *assignments;
	int			i, j, k, iter;
	
	/* Allocate memory */
	centroids = (float *) palloc(numClusters * dim * sizeof(float));
	newCentroids = (float *) palloc0(numClusters * dim * sizeof(float));
	clusterCounts = (int *) palloc0(numClusters * sizeof(int));
	assignments = (int *) palloc(numVectors * sizeof(int));
	
	/* Initialize centroids randomly from data */
	for (i = 0; i < numClusters; i++)
	{
		int			idx = (int) (RandomDouble() * numVectors);
		if (idx >= numVectors)
			idx = numVectors - 1;
		memcpy(&centroids[i * dim], &data[idx * dim], dim * sizeof(float));
	}
	
	/* K-means iterations */
	for (iter = 0; iter < maxIterations; iter++)
	{
		bool		changed = false;
		
		/* Reset accumulators */
		memset(newCentroids, 0, numClusters * dim * sizeof(float));
		memset(clusterCounts, 0, numClusters * sizeof(int));
		
		/* Assign each vector to nearest centroid */
		for (i = 0; i < numVectors; i++)
		{
			float		minDist = FLT_MAX;
			int			bestCluster = 0;
			
			for (j = 0; j < numClusters; j++)
			{
				float dist = ComputeL2Squared(&data[i * dim], &centroids[j * dim], dim);
				if (dist < minDist)
				{
					minDist = dist;
					bestCluster = j;
				}
			}
			
			if (assignments[i] != bestCluster)
				changed = true;
			assignments[i] = bestCluster;
			
			/* Accumulate for new centroid */
			for (k = 0; k < dim; k++)
				newCentroids[bestCluster * dim + k] += data[i * dim + k];
			clusterCounts[bestCluster]++;
		}
		
		/* Update centroids */
		for (j = 0; j < numClusters; j++)
		{
			if (clusterCounts[j] > 0)
			{
				for (k = 0; k < dim; k++)
					centroids[j * dim + k] = newCentroids[j * dim + k] / clusterCounts[j];
			}
		}
		
		/* Check for convergence */
		if (!changed && iter > 0)
			break;
	}
	
	pfree(newCentroids);
	pfree(clusterCounts);
	pfree(assignments);
	
	return centroids;
}

/*
 * Generate PQ codebook from sample vectors
 */
PQCodebook *
PQGenerateCodebook(float *samples, int sampleCount, int dim,
				   int subvectorNum, int clusterNum)
{
	PQCodebook *codebook;
	int			subvectorDim;
	int			codebookSize;
	int			i, j;
	float	   *subvectorData;
	float	   *centroids;
	
	if (dim % subvectorNum != 0)
		ereport(ERROR,
				(errcode(ERRCODE_INVALID_PARAMETER_VALUE),
				 errmsg("dimension %d must be divisible by subvector number %d",
						dim, subvectorNum)));
	
	subvectorDim = dim / subvectorNum;
	codebookSize = PQ_CODEBOOK_SIZE(dim, subvectorNum, clusterNum);
	
	codebook = (PQCodebook *) palloc0(codebookSize);
	SET_VARSIZE(codebook, codebookSize);
	codebook->dim = dim;
	codebook->subvectorNum = subvectorNum;
	codebook->clusterNum = clusterNum;
	codebook->subvectorDim = subvectorDim;
	
	/* Allocate temporary buffer for subvector extraction */
	subvectorData = (float *) palloc(sampleCount * subvectorDim * sizeof(float));
	
	/* Train codebook for each subvector */
	for (i = 0; i < subvectorNum; i++)
	{
		/* Extract subvector from each sample */
		for (j = 0; j < sampleCount; j++)
		{
			memcpy(&subvectorData[j * subvectorDim],
				   &samples[j * dim + i * subvectorDim],
				   subvectorDim * sizeof(float));
		}
		
		/* Run k-means on this subvector */
		centroids = KMeansClustering(subvectorData, sampleCount, subvectorDim,
									 clusterNum, PQ_KMEANS_ITERATIONS);
		
		/* Store centroids in codebook */
		/* Layout: for each cluster, store all subvector centroids together */
		for (j = 0; j < clusterNum; j++)
		{
			memcpy(&codebook->centroids[j * dim + i * subvectorDim],
				   &centroids[j * subvectorDim],
				   subvectorDim * sizeof(float));
		}
		
		pfree(centroids);
	}
	
	pfree(subvectorData);
	
	return codebook;
}

/*
 * Encode a vector using PQ codebook
 */
VectorPQ *
PQEncodeVector(Vector *v, PQCodebook *codebook)
{
	VectorPQ   *pq;
	int			dim = v->dim;
	int			subvectorNum = codebook->subvectorNum;
	int			subvectorDim = codebook->subvectorDim;
	int			clusterNum = codebook->clusterNum;
	int			encodedSize;
	uint8	   *codes;
	int			i, j;
	
	if (dim != codebook->dim)
		ereport(ERROR,
				(errcode(ERRCODE_INVALID_PARAMETER_VALUE),
				 errmsg("vector dimension %d does not match codebook dimension %d",
						dim, codebook->dim)));
	
	encodedSize = VECTOR_PQ_SIZE(subvectorNum);
	pq = (VectorPQ *) palloc0(encodedSize);
	SET_VARSIZE(pq, encodedSize);
	pq->dim = dim;
	PQ_SET_ENCODING(pq, PQ_ENCODING_SHUFFLE);  /* Use shuffle-optimized encoding */
	
	codes = pq->codes;
	
	/* Encode each subvector with batch reordering for SIMD optimization */
	for (i = 0; i < subvectorNum; i++)
	{
		float		minDist = FLT_MAX;
		int			bestCluster = 0;
		
		/* Find nearest centroid */
		for (j = 0; j < clusterNum; j++)
		{
			float dist = ComputeL2Squared(&v->x[i * subvectorDim],
										  &codebook->centroids[j * dim + i * subvectorDim],
										  subvectorDim);
			if (dist < minDist)
			{
				minDist = dist;
				bestCluster = j;
			}
		}
		
		/* Pack with shuffle-optimized reordering:
		 * When CLUSTER_NUM == 16 (4-bit codes), reorder indices to align with SIMD shuffle
		 * Standard order: [sv0_hi, sv1_lo, sv2_hi, sv3_lo, ...]
		 * Shuffle order:  [sv0_hi, sv2_hi, sv1_lo, sv3_lo, ...] (when PQ_BATCH=2)
		 */
		if (clusterNum == 16 && PQ_BATCH > 1)
		{
			size_t index = PQ_SHUFFLE_INDEX(i, PQ_BATCH);
			
			if (i % (PQ_BATCH << 1) >= PQ_BATCH)
				codes[index] = (codes[index] & 0xF0) | (bestCluster & 0x0F);  /* Low nibble */
			else
				codes[index] = (codes[index] & 0x0F) | ((bestCluster & 0x0F) << 4);  /* High nibble */
		}
		else
		{
			/* Standard sequential packing (fallback) */
			if (i % 2 == 0)
				codes[i / 2] = (bestCluster & 0x0F) << 4;
			else
				codes[i / 2] |= (bestCluster & 0x0F);
		}
	}
	
	return pq;
}

/*
 * Encode a half vector using PQ codebook
 */
VectorPQ *
PQEncodeHalfVector(HalfVector *v, PQCodebook *codebook)
{
	VectorPQ   *pq;
	int			dim = v->dim;
	int			subvectorNum = codebook->subvectorNum;
	int			subvectorDim = codebook->subvectorDim;
	int			clusterNum = codebook->clusterNum;
	int			encodedSize;
	uint8	   *codes;
	int			i, j, k;
	
	if (dim != codebook->dim)
		ereport(ERROR,
				(errcode(ERRCODE_INVALID_PARAMETER_VALUE),
				 errmsg("vector dimension %d does not match codebook dimension %d",
						dim, codebook->dim)));
	
	encodedSize = VECTOR_PQ_SIZE(subvectorNum);
	pq = (VectorPQ *) palloc0(encodedSize);
	SET_VARSIZE(pq, encodedSize);
	pq->dim = dim;
	PQ_SET_ENCODING(pq, PQ_ENCODING_SHUFFLE);  /* Use shuffle-optimized encoding */
	
	codes = pq->codes;
	
	/* Encode each subvector with batch reordering for SIMD optimization */
	for (i = 0; i < subvectorNum; i++)
	{
		float		minDist = FLT_MAX;
		int			bestCluster = 0;
		
		/* Find nearest centroid */
		for (j = 0; j < clusterNum; j++)
		{
			float dist = 0.0f;
			for (k = 0; k < subvectorDim; k++)
			{
				float val = HalfToFloat4(v->x[i * subvectorDim + k]);
				float diff = val - codebook->centroids[j * dim + i * subvectorDim + k];
				dist += diff * diff;
			}
			if (dist < minDist)
			{
				minDist = dist;
				bestCluster = j;
			}
		}
		
		/* Pack with shuffle-optimized reordering (same as PQEncodeVector) */
		if (clusterNum == 16 && PQ_BATCH > 1)
		{
			size_t index = PQ_SHUFFLE_INDEX(i, PQ_BATCH);
			
			if (i % (PQ_BATCH << 1) >= PQ_BATCH)
				codes[index] = (codes[index] & 0xF0) | (bestCluster & 0x0F);  /* Low nibble */
			else
				codes[index] = (codes[index] & 0x0F) | ((bestCluster & 0x0F) << 4);  /* High nibble */
		}
		else
		{
			/* Standard sequential packing (fallback) */
			if (i % 2 == 0)
				codes[i / 2] = (bestCluster & 0x0F) << 4;
			else
				codes[i / 2] |= (bestCluster & 0x0F);
		}
	}
	
	return pq;
}

/*
 * Compute distance table for a query vector
 * This precomputes distances from query to all centroids
 * 
 * useQuantized: if true, quantize distances to uint8 for memory efficiency
 */
PQDistTable *
PQComputeDistTable(Vector *query, PQCodebook *codebook, bool useQuantized)
{
	PQDistTable *distTable;
	int			dim = query->dim;
	int			subvectorNum = codebook->subvectorNum;
	int			subvectorDim = codebook->subvectorDim;
	int			clusterNum = codebook->clusterNum;
	int			tableSize;
	int			i, j;
	float		qmin, qmax;
	float	   *tempDistances = NULL;
	
	if (dim != codebook->dim)
		ereport(ERROR,
				(errcode(ERRCODE_INVALID_PARAMETER_VALUE),
				 errmsg("query dimension %d does not match codebook dimension %d",
						dim, codebook->dim)));
	
	/* Allocate table */
	if (useQuantized)
	{
		tableSize = PQ_DIST_TABLE_SIZE_QUANTIZED(subvectorNum, clusterNum);
		distTable = (PQDistTable *) palloc(tableSize);
		/* Allocate temporary float buffer for quantization */
		tempDistances = (float *) palloc(sizeof(float) * subvectorNum * clusterNum);
	}
	else
	{
		tableSize = PQ_DIST_TABLE_SIZE(subvectorNum, clusterNum);
		distTable = (PQDistTable *) palloc(tableSize);
	}
	
	distTable->subvectorNum = subvectorNum;
	distTable->clusterNum = clusterNum;
	distTable->useQuantized = useQuantized;
	
	/* Compute distance from query subvector to each centroid */
	qmin = FLT_MAX;
	qmax = 0.0f;
	
	for (i = 0; i < subvectorNum; i++)
	{
		for (j = 0; j < clusterNum; j++)
		{
			float dist = ComputeL2Squared(&query->x[i * subvectorDim],
										  &codebook->centroids[j * dim + i * subvectorDim],
										  subvectorDim);
			
			if (useQuantized)
			{
				tempDistances[i * clusterNum + j] = dist;
				/* Track min/max for quantization */
				if (dist < qmin)
					qmin = dist;
				if (dist > qmax)
					qmax = dist;
			}
			else
			{
				PQ_DIST_TABLE_FLOAT_PTR(distTable)[i * clusterNum + j] = dist;
			}
		}
	}
	
	/* Quantize to uint8 if requested */
	if (useQuantized)
	{
		float scale = (qmax - qmin);
		
		/* Avoid division by zero */
		if (scale < 1e-10f)
			scale = 1.0f;
		
		distTable->qmin = qmin;
		distTable->qscale = scale / 255.0f;
		
		/* Quantize each distance to uint8 */
		for (i = 0; i < subvectorNum * clusterNum; i++)
		{
			float normalized = (tempDistances[i] - qmin) / scale;
			if (normalized > 1.0f)
				normalized = 1.0f;
			if (normalized < 0.0f)
				normalized = 0.0f;
			PQ_DIST_TABLE_UINT8_PTR(distTable)[i] = (uint8)(255.0f * normalized);
		}
		
		pfree(tempDistances);
	}
	
	return distTable;
}

/*
 * Compute distance table for a half vector query
 * 
 * useQuantized: if true, quantize distances to uint8 for memory efficiency
 */
PQDistTable *
PQComputeDistTableHalfVec(HalfVector *query, PQCodebook *codebook, bool useQuantized)
{
	PQDistTable *distTable;
	int			dim = query->dim;
	int			subvectorNum = codebook->subvectorNum;
	int			subvectorDim = codebook->subvectorDim;
	int			clusterNum = codebook->clusterNum;
	int			tableSize;
	int			i, j, k;
	float		qmin, qmax;
	float	   *tempDistances = NULL;
	
	if (dim != codebook->dim)
		ereport(ERROR,
				(errcode(ERRCODE_INVALID_PARAMETER_VALUE),
				 errmsg("query dimension %d does not match codebook dimension %d",
						dim, codebook->dim)));
	
	/* Allocate table */
	if (useQuantized)
	{
		tableSize = PQ_DIST_TABLE_SIZE_QUANTIZED(subvectorNum, clusterNum);
		distTable = (PQDistTable *) palloc(tableSize);
		/* Allocate temporary float buffer for quantization */
		tempDistances = (float *) palloc(sizeof(float) * subvectorNum * clusterNum);
	}
	else
	{
		tableSize = PQ_DIST_TABLE_SIZE(subvectorNum, clusterNum);
		distTable = (PQDistTable *) palloc(tableSize);
	}
	
	distTable->subvectorNum = subvectorNum;
	distTable->clusterNum = clusterNum;
	distTable->useQuantized = useQuantized;
	
	/* Compute distance from query subvector to each centroid */
	qmin = FLT_MAX;
	qmax = 0.0f;
	
	for (i = 0; i < subvectorNum; i++)
	{
		for (j = 0; j < clusterNum; j++)
		{
			float dist = 0.0f;
			for (k = 0; k < subvectorDim; k++)
			{
				float val = HalfToFloat4(query->x[i * subvectorDim + k]);
				float diff = val - codebook->centroids[j * dim + i * subvectorDim + k];
				dist += diff * diff;
			}
			
			if (useQuantized)
			{
				tempDistances[i * clusterNum + j] = dist;
				/* Track min/max for quantization */
				if (dist < qmin)
					qmin = dist;
				if (dist > qmax)
					qmax = dist;
			}
			else
			{
				PQ_DIST_TABLE_FLOAT_PTR(distTable)[i * clusterNum + j] = dist;
			}
		}
	}
	
	/* Quantize to uint8 if requested */
	if (useQuantized)
	{
		float scale = (qmax - qmin);
		
		/* Avoid division by zero */
		if (scale < 1e-10f)
			scale = 1.0f;
		
		distTable->qmin = qmin;
		distTable->qscale = scale / 255.0f;
		
		/* Quantize each distance to uint8 */
		for (i = 0; i < subvectorNum * clusterNum; i++)
		{
			float normalized = (tempDistances[i] - qmin) / scale;
			if (normalized > 1.0f)
				normalized = 1.0f;
			if (normalized < 0.0f)
				normalized = 0.0f;
			PQ_DIST_TABLE_UINT8_PTR(distTable)[i] = (uint8)(255.0f * normalized);
		}
		
		pfree(tempDistances);
	}
	
	return distTable;
}

/*
 * Scalar version: Compute L2 squared distance using float distance table
 * Standard ADC (Asymmetric Distance Computation) with 4-bit code extraction
 * Supports both standard and shuffle-encoded formats
 */
static float
PQL2SquaredDistance_Scalar_Float(VectorPQ *a, PQDistTable *distTable)
{
	float		result = 0.0f;
	int			subvectorNum = distTable->subvectorNum;
	int			clusterNum = distTable->clusterNum;
	uint8	   *codes = a->codes;
	int			i;
	bool		isShuffleEncoded = (PQ_GET_ENCODING(a) == PQ_ENCODING_SHUFFLE);
	
	for (i = 0; i < subvectorNum; i++)
	{
		int			clusterIdx;
		
		/* Extract cluster index (4-bit) - format depends on encoding */
		if (isShuffleEncoded && clusterNum == 16 && PQ_BATCH > 1)
		{
			/* Shuffle-encoded format: use reordered indexing */
			size_t byteIdx = PQ_SHUFFLE_INDEX(i, PQ_BATCH);
			if (i % (PQ_BATCH << 1) >= PQ_BATCH)
				clusterIdx = codes[byteIdx] & 0x0F;  /* Low nibble */
			else
				clusterIdx = (codes[byteIdx] >> 4) & 0x0F;  /* High nibble */
		}
		else
		{
			/* Standard sequential format */
			if (i % 2 == 0)
				clusterIdx = PQ_GET_HIGH_NIBBLE(codes[i / 2]);
			else
				clusterIdx = PQ_GET_LOW_NIBBLE(codes[i / 2]);
		}
		
		/* Look up precomputed distance */
		result += PQ_DIST_TABLE_FLOAT_PTR(distTable)[i * clusterNum + clusterIdx];
	}
	
	return result;
}

/*
 * Scalar version: Compute L2 squared distance using quantized distance table
 * Uses uint8 quantized distances with dequantization
 * Supports both standard and shuffle-encoded formats
 */
static float
PQL2SquaredDistance_Scalar_Quantized(VectorPQ *a, PQDistTable *distTable)
{
	float		result = 0.0f;
	int			subvectorNum = distTable->subvectorNum;
	int			clusterNum = distTable->clusterNum;
	uint8	   *codes = a->codes;
	float		qmin = distTable->qmin;
	float		qscale = distTable->qscale;
	int			i;
	bool		isShuffleEncoded = (PQ_GET_ENCODING(a) == PQ_ENCODING_SHUFFLE);
	
	for (i = 0; i < subvectorNum; i++)
	{
		int			clusterIdx;
		uint8		quantDist;
		
		/* Extract cluster index (4-bit) - format depends on encoding */
		if (isShuffleEncoded && clusterNum == 16 && PQ_BATCH > 1)
		{
			/* Shuffle-encoded format: use reordered indexing */
			size_t byteIdx = PQ_SHUFFLE_INDEX(i, PQ_BATCH);
			if (i % (PQ_BATCH << 1) >= PQ_BATCH)
				clusterIdx = codes[byteIdx] & 0x0F;  /* Low nibble */
			else
				clusterIdx = (codes[byteIdx] >> 4) & 0x0F;  /* High nibble */
		}
		else
		{
			/* Standard sequential format */
			if (i % 2 == 0)
				clusterIdx = PQ_GET_HIGH_NIBBLE(codes[i / 2]);
			else
				clusterIdx = PQ_GET_LOW_NIBBLE(codes[i / 2]);
		}
		
		/* Look up quantized distance and dequantize */
		quantDist = PQ_DIST_TABLE_UINT8_PTR(distTable)[i * clusterNum + clusterIdx];
		result += qmin + (float)quantDist * qscale;
	}
	
	return result;
}

#ifdef __x86_64__
/*
 * AVX2 version: Compute L2 squared distance using quantized distance table
 * 
 * This optimizes the hot path by processing multiple subvectors at once using SIMD.
 * For now, we use a simpler approach that still benefits from better cache locality
 * and potential auto-vectorization. A more advanced implementation using 
 * _mm256_shuffle_epi8 for direct table lookup can be added later.
 */
__attribute__((target("avx2")))
static float
PQL2SquaredDistance_AVX2_Quantized(VectorPQ *a, PQDistTable *distTable)
{
	int			subvectorNum = distTable->subvectorNum;
	int			clusterNum = distTable->clusterNum;
	uint8	   *codes = a->codes;
	float		qmin = distTable->qmin;
	float		qscale = distTable->qscale;
	
	/* Only optimize for 16 clusters (4-bit codes) */
	if (clusterNum != 16)
		return PQL2SquaredDistance_Scalar_Quantized(a, distTable);
	
	/* Accumulate in 32-bit integers to use integer SIMD */
	__m256i		sum_vec = _mm256_setzero_si256();
	int			i;
	
	/* Process 8 subvectors at a time */
	for (i = 0; i + 7 < subvectorNum; i += 8)
	{
		/* Extract 8 cluster indices (4 bytes = 8 4-bit codes) */
		uint32_t packed = *(uint32_t*)&codes[i / 2];
		
		/* Extract each 4-bit code and lookup distance */
		uint32_t idx0 = (packed >> 0) & 0x0F;
		uint32_t idx1 = (packed >> 4) & 0x0F;
		uint32_t idx2 = (packed >> 8) & 0x0F;
		uint32_t idx3 = (packed >> 12) & 0x0F;
		uint32_t idx4 = (packed >> 16) & 0x0F;
		uint32_t idx5 = (packed >> 20) & 0x0F;
		uint32_t idx6 = (packed >> 24) & 0x0F;
		uint32_t idx7 = (packed >> 28) & 0x0F;
		
		/* Load quantized distances */
		uint8_t d0 = PQ_DIST_TABLE_UINT8_PTR(distTable)[(i + 0) * clusterNum + idx0];
		uint8_t d1 = PQ_DIST_TABLE_UINT8_PTR(distTable)[(i + 1) * clusterNum + idx1];
		uint8_t d2 = PQ_DIST_TABLE_UINT8_PTR(distTable)[(i + 2) * clusterNum + idx2];
		uint8_t d3 = PQ_DIST_TABLE_UINT8_PTR(distTable)[(i + 3) * clusterNum + idx3];
		uint8_t d4 = PQ_DIST_TABLE_UINT8_PTR(distTable)[(i + 4) * clusterNum + idx4];
		uint8_t d5 = PQ_DIST_TABLE_UINT8_PTR(distTable)[(i + 5) * clusterNum + idx5];
		uint8_t d6 = PQ_DIST_TABLE_UINT8_PTR(distTable)[(i + 6) * clusterNum + idx6];
		uint8_t d7 = PQ_DIST_TABLE_UINT8_PTR(distTable)[(i + 7) * clusterNum + idx7];
		
		/* Pack into 256-bit vector and accumulate */
		__m256i dists = _mm256_set_epi32(d7, d6, d5, d4, d3, d2, d1, d0);
		sum_vec = _mm256_add_epi32(sum_vec, dists);
	}
	
	/* Horizontal sum of 8 int32 values */
	__m128i sum_128 = _mm_add_epi32(_mm256_extracti128_si256(sum_vec, 0), 
									 _mm256_extracti128_si256(sum_vec, 1));
	sum_128 = _mm_hadd_epi32(sum_128, sum_128);
	sum_128 = _mm_hadd_epi32(sum_128, sum_128);
	
	uint32_t sum_int = _mm_cvtsi128_si32(sum_128);
	float result = (float)sum_int;
	
	/* Handle remaining subvectors */
	for (; i < subvectorNum; i++)
	{
		int			clusterIdx;
		uint8		quantDist;
		
		if (i % 2 == 0)
			clusterIdx = PQ_GET_HIGH_NIBBLE(codes[i / 2]);
		else
			clusterIdx = PQ_GET_LOW_NIBBLE(codes[i / 2]);
		
		quantDist = PQ_DIST_TABLE_UINT8_PTR(distTable)[i * clusterNum + clusterIdx];
		result += (float)quantDist;
	}
	
	/* Dequantize: result = qmin + sum * qscale */
	return qmin + result * qscale;
}

/*
 * AVX2 Shuffle version: Compute L2 squared distance using shuffle-based table lookup
 * 
 * This version uses _mm256_shuffle_epi8 to perform lookups directly in SIMD registers,
 * eliminating memory access latency. Requires shuffle-encoded VectorPQ format.
 * 
 * Key optimization: Distance table (16 bytes per subvector) fits in XMM register,
 * allowing direct register-to-register shuffle operations.
 */
__attribute__((target("avx2")))
static float
PQL2SquaredDistance_AVX2_Shuffle(VectorPQ *a, PQDistTable *distTable)
{
	int			subvectorNum = distTable->subvectorNum;
	int			clusterNum = distTable->clusterNum;
	uint8	   *codes = a->codes;
	uint8	   *distData = PQ_DIST_TABLE_UINT8_PTR(distTable);
	float		qmin = distTable->qmin;
	float		qscale = distTable->qscale;
	
	/* Only optimize for 16 clusters (4-bit codes) with shuffle encoding */
	if (clusterNum != 16 || PQ_GET_ENCODING(a) != PQ_ENCODING_SHUFFLE)
		return PQL2SquaredDistance_Scalar_Quantized(a, distTable);
	
	/* Accumulate in 32-bit integers */
	__m256i		sum_vec = _mm256_setzero_si256();
	int			i;
	
	/* Process subvectors in batches aligned to shuffle encoding */
	/* Each iteration processes 4 subvectors (2 bytes of codes = 4 nibbles) */
	for (i = 0; i + 3 < subvectorNum; i += 4)
	{
		/* Load distance tables for 4 consecutive subvectors into 128-bit lanes
		 * Each subvector has 16 uint8 distances (one per cluster)
		 */
		__m128i table0 = _mm_loadu_si128((__m128i*)&distData[(i + 0) * 16]);
		__m128i table1 = _mm_loadu_si128((__m128i*)&distData[(i + 1) * 16]);
		__m128i table2 = _mm_loadu_si128((__m128i*)&distData[(i + 2) * 16]);
		__m128i table3 = _mm_loadu_si128((__m128i*)&distData[(i + 3) * 16]);
		
		/* Load 2 bytes of encoded indices (4 nibbles = 4 subvector indices)
		 * Shuffle encoding ensures these are properly aligned
		 */
		uint8_t code0 = codes[i / 2];
		uint8_t code1 = codes[i / 2 + 1];
		
		/* Extract 4-bit indices from shuffle-encoded format */
		uint8_t idx0 = (code0 >> 4) & 0x0F;  /* High nibble */
		uint8_t idx1 = (code1 >> 4) & 0x0F;  /* High nibble */
		uint8_t idx2 = code0 & 0x0F;         /* Low nibble */
		uint8_t idx3 = code1 & 0x0F;         /* Low nibble */
		
		/* Create shuffle masks (broadcast index to all 16 bytes)
		 * _mm_shuffle_epi8 will use these to extract distances
		 */
		__m128i mask0 = _mm_set1_epi8(idx0);
		__m128i mask1 = _mm_set1_epi8(idx1);
		__m128i mask2 = _mm_set1_epi8(idx2);
		__m128i mask3 = _mm_set1_epi8(idx3);
		
		/* Shuffle to lookup distances (only byte 0 of result is valid) */
		__m128i dist0 = _mm_shuffle_epi8(table0, mask0);
		__m128i dist1 = _mm_shuffle_epi8(table1, mask1);
		__m128i dist2 = _mm_shuffle_epi8(table2, mask2);
		__m128i dist3 = _mm_shuffle_epi8(table3, mask3);
		
		/* Extract first byte (the looked-up distance) */
		uint32_t d0 = _mm_cvtsi128_si32(dist0) & 0xFF;
		uint32_t d1 = _mm_cvtsi128_si32(dist1) & 0xFF;
		uint32_t d2 = _mm_cvtsi128_si32(dist2) & 0xFF;
		uint32_t d3 = _mm_cvtsi128_si32(dist3) & 0xFF;
		
		/* Accumulate to sum */
		__m256i dists = _mm256_setr_epi32(d0, d1, d2, d3, 0, 0, 0, 0);
		sum_vec = _mm256_add_epi32(sum_vec, dists);
	}
	
	/* Horizontal sum */
	__m128i sum_128 = _mm_add_epi32(_mm256_extracti128_si256(sum_vec, 0), 
									 _mm256_extracti128_si256(sum_vec, 1));
	sum_128 = _mm_hadd_epi32(sum_128, sum_128);
	sum_128 = _mm_hadd_epi32(sum_128, sum_128);
	
	uint32_t sum_int = _mm_cvtsi128_si32(sum_128);
	float result = (float)sum_int;
	
	/* Handle remaining subvectors (scalar fallback) */
	for (; i < subvectorNum; i++)
	{
		int			clusterIdx;
		uint8		quantDist;
		
		/* Extract index from shuffle-encoded format */
		size_t byteIdx = PQ_SHUFFLE_INDEX(i, PQ_BATCH);
		if (i % (PQ_BATCH << 1) >= PQ_BATCH)
			clusterIdx = codes[byteIdx] & 0x0F;  /* Low nibble */
		else
			clusterIdx = (codes[byteIdx] >> 4) & 0x0F;  /* High nibble */
		
		quantDist = distData[i * clusterNum + clusterIdx];
		result += (float)quantDist;
	}
	
	/* Dequantize: result = qmin + sum * qscale */
	return qmin + result * qscale;
}
#endif /* __x86_64__ */

/*
 * Compute L2 squared distance using precomputed distance table (ADC)
 * This is the main search-time distance function
 * 
 * Dispatches to optimized implementations based on:
 * - Whether distance table is quantized
 * - CPU capabilities (AVX2 support)
 */
/*
 * Compute L2 squared distance using precomputed distance table (ADC)
 * This is the main search-time distance function
 * 
 * Dispatches to optimized implementations based on:
 * - VectorPQ encoding format (shuffle vs standard)
 * - Whether distance table is quantized
 * - CPU capabilities (AVX2 support)
 */
float
PQL2SquaredDistance(VectorPQ *a, PQDistTable *distTable)
{
	/* Dispatch based on quantization and SIMD availability */
	if (distTable->useQuantized)
	{
#ifdef __x86_64__
		/* Use shuffle-optimized version for shuffle-encoded vectors */
		if (PQ_GET_ENCODING(a) == PQ_ENCODING_SHUFFLE)
			return PQL2SquaredDistance_AVX2_Shuffle(a, distTable);
		else
			return PQL2SquaredDistance_AVX2_Quantized(a, distTable);
#else
		/* Fallback to scalar quantized version */
		return PQL2SquaredDistance_Scalar_Quantized(a, distTable);
#endif
	}
	else
	{
		/* Use float version (no quantization) */
		return PQL2SquaredDistance_Scalar_Float(a, distTable);
	}
}

/*
 * Compute L2 squared distance between two PQ encoded vectors (SDC)
 * This requires the codebook to reconstruct and compare
 */
float
PQL2SquaredDistancePQ(VectorPQ *a, VectorPQ *b, PQCodebook *codebook)
{
	float		result = 0.0f;
	int			subvectorNum = codebook->subvectorNum;
	int			subvectorDim = codebook->subvectorDim;
	int			dim = codebook->dim;
	int			clusterNum = codebook->clusterNum;
	uint8	   *codesA = a->codes;
	uint8	   *codesB = b->codes;
	bool		isShuffleEncoded = (PQ_GET_ENCODING(a) == PQ_ENCODING_SHUFFLE);
	int			i;
	
	for (i = 0; i < subvectorNum; i++)
	{
		int			clusterA, clusterB;
		
		/* Extract cluster indices - format depends on encoding */
		if (isShuffleEncoded && clusterNum == 16 && PQ_BATCH > 1)
		{
			/* Shuffle-encoded format */
			size_t byteIdx = PQ_SHUFFLE_INDEX(i, PQ_BATCH);
			if (i % (PQ_BATCH << 1) >= PQ_BATCH)
			{
				clusterA = codesA[byteIdx] & 0x0F;
				clusterB = codesB[byteIdx] & 0x0F;
			}
			else
			{
				clusterA = (codesA[byteIdx] >> 4) & 0x0F;
				clusterB = (codesB[byteIdx] >> 4) & 0x0F;
			}
		}
		else
		{
			/* Standard sequential format */
			if (i % 2 == 0)
			{
				clusterA = PQ_GET_HIGH_NIBBLE(codesA[i / 2]);
				clusterB = PQ_GET_HIGH_NIBBLE(codesB[i / 2]);
			}
			else
			{
				clusterA = PQ_GET_LOW_NIBBLE(codesA[i / 2]);
				clusterB = PQ_GET_LOW_NIBBLE(codesB[i / 2]);
			}
		}
		
		/* Compute distance between centroids */
		result += ComputeL2Squared(&codebook->centroids[clusterA * dim + i * subvectorDim],
								   &codebook->centroids[clusterB * dim + i * subvectorDim],
								   subvectorDim);
	}
	
	return result;
}

/*
 * Rerank: compute exact L2 distance by reconstructing vector
 * Supports both standard and shuffle-encoded formats
 */
float
PQRerankL2Distance(VectorPQ *pq, Vector *originalQuery, PQCodebook *codebook)
{
	float		result = 0.0f;
	int			dim = codebook->dim;
	int			subvectorNum = codebook->subvectorNum;
	int			subvectorDim = codebook->subvectorDim;
	int			clusterNum = codebook->clusterNum;
	uint8	   *codes = pq->codes;
	bool		isShuffleEncoded = (PQ_GET_ENCODING(pq) == PQ_ENCODING_SHUFFLE);
	int			i, k;
	
	for (i = 0; i < subvectorNum; i++)
	{
		int			clusterIdx;
		
		/* Extract cluster index - format depends on encoding */
		if (isShuffleEncoded && clusterNum == 16 && PQ_BATCH > 1)
		{
			/* Shuffle-encoded format: use reordered indexing */
			size_t byteIdx = PQ_SHUFFLE_INDEX(i, PQ_BATCH);
			if (i % (PQ_BATCH << 1) >= PQ_BATCH)
				clusterIdx = codes[byteIdx] & 0x0F;  /* Low nibble */
			else
				clusterIdx = (codes[byteIdx] >> 4) & 0x0F;  /* High nibble */
		}
		else
		{
			/* Standard sequential format */
			if (i % 2 == 0)
				clusterIdx = PQ_GET_HIGH_NIBBLE(codes[i / 2]);
			else
				clusterIdx = PQ_GET_LOW_NIBBLE(codes[i / 2]);
		}
		
		/* Compute distance between query and centroid */
		for (k = 0; k < subvectorDim; k++)
		{
			float diff = originalQuery->x[i * subvectorDim + k] -
						 codebook->centroids[clusterIdx * dim + i * subvectorDim + k];
			result += diff * diff;
		}
	}
	
	return sqrtf(result);
}

/*
 * Initialize ADSampling ratio array
 * Formula from HNSW-Flash: ratio[i] = (i/D) * (1 + epsilon0/sqrt(i))^2
 * 
 * @param ratioArray: pre-allocated array of size (subvectorNum + 1)
 * @param subvectorNum: number of subvectors (D)
 */
void
PQInitADSamplingRatio(float *ratioArray, int subvectorNum)
{
	float	epsilon0 = PQ_ADSAMPLING_EPSILON;
	int		i;
	
	ratioArray[0] = 0.0f;  /* Not used, but initialize for safety */
	
	for (i = 1; i <= subvectorNum; i++)
	{
		float	ratio_i = (float)i / (float)subvectorNum;
		float	scale = 1.0f + epsilon0 / sqrtf((float)i);
		ratioArray[i] = ratio_i * scale * scale;
	}
}

/*
 * Compute L2 squared distance with ADSampling early termination
 * 
 * This function computes partial distance sums and checks if the partial
 * distance exceeds the threshold (lowerBound * ratio[i]) at each checkpoint.
 * If it does, we can terminate early knowing this candidate is worse than
 * the current best.
 * 
 * @param a: PQ encoded vector
 * @param distTable: precomputed query-to-centroid distance table
 * @param lowerBound: current best distance (for early termination)
 * @return: FLT_MAX if terminated early, otherwise the full distance
 */
float
PQL2SquaredDistanceADSampling(VectorPQ *a, PQDistTable *distTable, float lowerBound)
{
	int			subvectorNum = distTable->subvectorNum;
	int			clusterNum = distTable->clusterNum;
	uint8	   *codes = a->codes;
	float		partialDist = 0.0f;
	bool		useQuantized = distTable->useQuantized;
	bool		isShuffleEncoded = (PQ_GET_ENCODING(a) == PQ_ENCODING_SHUFFLE);
	int			i;
	int			checkInterval = PQ_ADSAMPLING_CHECK_INTERVAL;
	float		epsilon0 = PQ_ADSAMPLING_EPSILON;
	
	/* If lowerBound is not set (first candidate), use standard distance */
	if (lowerBound <= 0.0f || lowerBound >= FLT_MAX)
	{
		return PQL2SquaredDistance(a, distTable);
	}
	
	/* Process subvectors with periodic early termination checks */
	if (useQuantized)
	{
		float qmin = distTable->qmin;
		float qscale = distTable->qscale;
		uint8 *distData = PQ_DIST_TABLE_UINT8_PTR(distTable);
		uint32 partialSum = 0;
		
		for (i = 0; i < subvectorNum; i++)
		{
			int		clusterIdx;
			
			/* Extract cluster index */
			if (isShuffleEncoded && clusterNum == 16 && PQ_BATCH > 1)
			{
				size_t byteIdx = PQ_SHUFFLE_INDEX(i, PQ_BATCH);
				if (i % (PQ_BATCH << 1) >= PQ_BATCH)
					clusterIdx = codes[byteIdx] & 0x0F;
				else
					clusterIdx = (codes[byteIdx] >> 4) & 0x0F;
			}
			else
			{
				if (i % 2 == 0)
					clusterIdx = PQ_GET_HIGH_NIBBLE(codes[i / 2]);
				else
					clusterIdx = PQ_GET_LOW_NIBBLE(codes[i / 2]);
			}
			
			/* Accumulate quantized distance */
			partialSum += distData[i * clusterNum + clusterIdx];
			
			/* Check for early termination every checkInterval subvectors */
			if ((i + 1) % checkInterval == 0)
			{
				/* Dequantize partial distance */
				partialDist = qmin * (i + 1) + (float)partialSum * qscale;
				
				/* Compute threshold: lowerBound * ratio[i+1] */
				float ratio_i = (float)(i + 1) / (float)subvectorNum;
				float scale = 1.0f + epsilon0 / sqrtf((float)(i + 1));
				float threshold = lowerBound * ratio_i * scale * scale;
				
				if (partialDist > threshold)
				{
					/* Early termination - this candidate is worse */
					return FLT_MAX;
				}
			}
		}
		
		/* Full distance computed */
		return qmin * subvectorNum + (float)partialSum * qscale;
	}
	else
	{
		/* Float version */
		float *distData = PQ_DIST_TABLE_FLOAT_PTR(distTable);
		
		for (i = 0; i < subvectorNum; i++)
		{
			int		clusterIdx;
			
			/* Extract cluster index */
			if (isShuffleEncoded && clusterNum == 16 && PQ_BATCH > 1)
			{
				size_t byteIdx = PQ_SHUFFLE_INDEX(i, PQ_BATCH);
				if (i % (PQ_BATCH << 1) >= PQ_BATCH)
					clusterIdx = codes[byteIdx] & 0x0F;
				else
					clusterIdx = (codes[byteIdx] >> 4) & 0x0F;
			}
			else
			{
				if (i % 2 == 0)
					clusterIdx = PQ_GET_HIGH_NIBBLE(codes[i / 2]);
				else
					clusterIdx = PQ_GET_LOW_NIBBLE(codes[i / 2]);
			}
			
			/* Accumulate float distance */
			partialDist += distData[i * clusterNum + clusterIdx];
			
			/* Check for early termination every checkInterval subvectors */
			if ((i + 1) % checkInterval == 0)
			{
				/* Compute threshold */
				float ratio_i = (float)(i + 1) / (float)subvectorNum;
				float scale = 1.0f + epsilon0 / sqrtf((float)(i + 1));
				float threshold = lowerBound * ratio_i * scale * scale;
				
				if (partialDist > threshold)
				{
					return FLT_MAX;
				}
			}
		}
		
		return partialDist;
	}
}

/*
 * PQLINK_CALC: Batch distance computation for multiple neighbors
 * 
 * This is a key optimization from HNSW-Flash that computes distances to
 * multiple neighbors simultaneously using SIMD. The neighbor PQ codes are
 * stored in a special interleaved layout optimized for SIMD shuffle operations.
 * 
 * @param distOut: output array of distances (size >= neighborCount)
 * @param distTable: precomputed query-to-centroid distance table
 * @param neighborCodes: interleaved PQ codes for all neighbors
 *                       Layout: For each byte position, codes from all 16 neighbors
 *                       [byte0_neighbor0..15][byte1_neighbor0..15]...
 * @param neighborCount: number of neighbors (should be <= PQ_VECTORS_PER_BLOCK)
 * @param pqCodeBytes: number of bytes per PQ code
 */
void
PQL2SquaredDistanceBatch(float *distOut, PQDistTable *distTable,
						 uint8 *neighborCodes, int neighborCount,
						 int pqCodeBytes)
{
	int		subvectorNum = distTable->subvectorNum;
	int		clusterNum = distTable->clusterNum;
	bool	useQuantized = distTable->useQuantized;
	int		i, j;
	
	/* Only optimize for 16 clusters (4-bit codes) */
	if (clusterNum != 16)
	{
		/* Fallback to scalar computation */
		for (i = 0; i < neighborCount; i++)
		{
			float dist = 0.0f;
			uint8 *codes = neighborCodes + i * pqCodeBytes;
			
			if (useQuantized)
			{
				float qmin = distTable->qmin;
				float qscale = distTable->qscale;
				uint8 *distData = PQ_DIST_TABLE_UINT8_PTR(distTable);
				
				for (j = 0; j < subvectorNum; j++)
				{
					int clusterIdx = (j % 2 == 0) ? 
						PQ_GET_HIGH_NIBBLE(codes[j / 2]) :
						PQ_GET_LOW_NIBBLE(codes[j / 2]);
					dist += (float)distData[j * clusterNum + clusterIdx];
				}
				distOut[i] = qmin * subvectorNum + dist * qscale;
			}
			else
			{
				float *distData = PQ_DIST_TABLE_FLOAT_PTR(distTable);
				for (j = 0; j < subvectorNum; j++)
				{
					int clusterIdx = (j % 2 == 0) ? 
						PQ_GET_HIGH_NIBBLE(codes[j / 2]) :
						PQ_GET_LOW_NIBBLE(codes[j / 2]);
					dist += distData[j * clusterNum + clusterIdx];
				}
				distOut[i] = dist;
			}
		}
		return;
	}
	
#ifdef __AVX2__
	if (useQuantized && neighborCount >= 16)
	{
		/*
		 * AVX2 optimized batch computation
		 * Process 16 neighbors simultaneously using shuffle instructions
		 * 
		 * The neighborCodes should be in interleaved format:
		 * [byte0 of all 16 neighbors][byte1 of all 16 neighbors]...
		 */
		float qmin = distTable->qmin;
		float qscale = distTable->qscale;
		uint8 *distData = PQ_DIST_TABLE_UINT8_PTR(distTable);
		
		/* Number of blocks of 16 neighbors */
		int numBlocks = neighborCount / 16;
		
		for (int block = 0; block < numBlocks; block++)
		{
			__m256i sum = _mm256_setzero_si256();
			__m256i low_mask = _mm256_set1_epi8(0x0F);
			
			uint8 *blockCodes = neighborCodes + block * 16 * pqCodeBytes;
			
			/* Process 2 subvectors per iteration (one byte of codes) */
			for (j = 0; j < subvectorNum; j += 2)
			{
				/* Load distance tables for 2 consecutive subvectors (32 bytes each) */
				__m256i table0 = _mm256_loadu_si256((__m256i*)&distData[j * 16]);
				__m256i table1 = _mm256_loadu_si256((__m256i*)&distData[(j + 1) * 16]);
				
				/* Load 16 bytes of codes (one byte from each neighbor) */
				__m128i codes128 = _mm_loadu_si128((__m128i*)(blockCodes + (j / 2) * 16));
				
				/* Extract high and low nibbles */
				__m128i codes_lo = _mm_and_si128(codes128, _mm256_castsi256_si128(low_mask));
				__m128i codes_hi = _mm_and_si128(_mm_srli_epi16(codes128, 4), 
												 _mm256_castsi256_si128(low_mask));
				
				/* Lookup distances using shuffle (16-way parallel) */
				__m128i dist0 = _mm_shuffle_epi8(_mm256_castsi256_si128(table0), codes_hi);
				__m128i dist1 = _mm_shuffle_epi8(_mm256_castsi256_si128(table1), codes_lo);
				
				/* Accumulate */
				__m128i pair_sum = _mm_add_epi8(dist0, dist1);
				sum = _mm256_add_epi16(sum, _mm256_cvtepu8_epi16(pair_sum));
			}
			
			/* Extract 16 results and convert to float */
			int16_t results[16];
			_mm256_storeu_si256((__m256i*)results, sum);
			
			for (i = 0; i < 16 && (block * 16 + i) < neighborCount; i++)
			{
				distOut[block * 16 + i] = qmin * subvectorNum + (float)results[i] * qscale;
			}
		}
		
		/* Handle remaining neighbors with scalar fallback */
		int remaining = neighborCount % 16;
		if (remaining > 0)
		{
			int startIdx = numBlocks * 16;
			for (i = startIdx; i < neighborCount; i++)
			{
				float dist = 0.0f;
				uint8 *codes = neighborCodes + i * pqCodeBytes;
				for (j = 0; j < subvectorNum; j++)
				{
					int clusterIdx = (j % 2 == 0) ? 
						PQ_GET_HIGH_NIBBLE(codes[j / 2]) :
						PQ_GET_LOW_NIBBLE(codes[j / 2]);
					dist += (float)distData[j * clusterNum + clusterIdx];
				}
				distOut[i] = qmin * subvectorNum + dist * qscale;
			}
		}
		return;
	}
#endif
	
	/* Scalar fallback for non-AVX2 or non-quantized */
	for (i = 0; i < neighborCount; i++)
	{
		float dist = 0.0f;
		uint8 *codes = neighborCodes + i * pqCodeBytes;
		
		if (useQuantized)
		{
			float qmin = distTable->qmin;
			float qscale = distTable->qscale;
			uint8 *distData = PQ_DIST_TABLE_UINT8_PTR(distTable);
			
			for (j = 0; j < subvectorNum; j++)
			{
				int clusterIdx = (j % 2 == 0) ? 
					PQ_GET_HIGH_NIBBLE(codes[j / 2]) :
					PQ_GET_LOW_NIBBLE(codes[j / 2]);
				dist += (float)distData[j * clusterNum + clusterIdx];
			}
			distOut[i] = qmin * subvectorNum + dist * qscale;
		}
		else
		{
			float *distData = PQ_DIST_TABLE_FLOAT_PTR(distTable);
			for (j = 0; j < subvectorNum; j++)
			{
				int clusterIdx = (j % 2 == 0) ? 
					PQ_GET_HIGH_NIBBLE(codes[j / 2]) :
					PQ_GET_LOW_NIBBLE(codes[j / 2]);
				dist += distData[j * clusterNum + clusterIdx];
			}
			distOut[i] = dist;
		}
	}
}

/*
 * Generate SDC (Symmetric Distance Computation) table
 * Precomputes distances between all pairs of cluster centroids
 * Then quantizes to uint8 using scalar quantization
 * Based on HNSW-Flash generate_codebooks() logic
 */
PQSDCTable *
PQGenerateSDCTable(PQCodebook *codebook)
{
	PQSDCTable *sdcTable;
	int			subvectorNum = codebook->subvectorNum;
	int			clusterNum = codebook->clusterNum;
	int			subvectorDim = codebook->subvectorDim;
	int			dim = codebook->dim;
	int			tableSize;
	float	   *floatDist;
	float		qmin = FLT_MAX;
	float		qmax = 0.0f;
	int			i, j1, j2, k;
	
	tableSize = PQ_SDC_TABLE_SIZE(subvectorNum, clusterNum);
	sdcTable = (PQSDCTable *) palloc0(tableSize);
	SET_VARSIZE(sdcTable, tableSize);
	sdcTable->subvectorNum = subvectorNum;
	sdcTable->clusterNum = clusterNum;
	
	/* Allocate temporary float distance buffer */
	floatDist = (float *) palloc(subvectorNum * clusterNum * clusterNum * sizeof(float));
	
	/* Compute distances between all pairs of centroids for each subvector */
	for (i = 0; i < subvectorNum; i++)
	{
		float maxDistThisSubvec = 0.0f;
		
		for (j1 = 0; j1 < clusterNum; j1++)
		{
			for (j2 = 0; j2 < clusterNum; j2++)
			{
				float dist = 0.0f;
				
				/* Compute L2 squared distance between centroids */
				for (k = 0; k < subvectorDim; k++)
				{
					float diff = codebook->centroids[j1 * dim + i * subvectorDim + k] -
								 codebook->centroids[j2 * dim + i * subvectorDim + k];
					dist += diff * diff;
				}
				
				floatDist[i * clusterNum * clusterNum + j1 * clusterNum + j2] = dist;
				
				/* Track min and max for quantization */
				if (dist < qmin)
					qmin = dist;
				if (dist > maxDistThisSubvec)
					maxDistThisSubvec = dist;
			}
		}
		qmax += maxDistThisSubvec;
	}
	
	/* Adjust qmax to be range */
	qmax -= qmin;
	if (qmax == 0.0f)
		qmax = 1.0f;  /* Avoid division by zero */
	
	sdcTable->qmin = qmin;
	sdcTable->qmax = qmax;
	
	/* Quantize distances to uint8 using scalar quantization */
	for (i = 0; i < subvectorNum; i++)
	{
		for (j1 = 0; j1 < clusterNum; j1++)
		{
			for (j2 = 0; j2 < clusterNum; j2++)
			{
				float value = (floatDist[i * clusterNum * clusterNum + j1 * clusterNum + j2] - qmin) / qmax;
				if (value > 1.0f)
					value = 1.0f;
				sdcTable->distances[i * clusterNum * clusterNum + j1 * clusterNum + j2] = 
					(uint8)(255.0f * value);
			}
		}
	}
	
	pfree(floatDist);
	
	return sdcTable;
}

/*
 * Compute SDC distance between two PQ encoded vectors
 * Uses precomputed SDC table for fast lookup
 * Supports both standard and shuffle-encoded formats
 */
float
PQSDCDistance(VectorPQ *a, VectorPQ *b, PQSDCTable *sdcTable)
{
	uint32		result = 0;
	int			subvectorNum = sdcTable->subvectorNum;
	int			clusterNum = sdcTable->clusterNum;
	uint8	   *codesA = a->codes;
	uint8	   *codesB = b->codes;
	bool		isShuffleEncoded = (PQ_GET_ENCODING(a) == PQ_ENCODING_SHUFFLE);
	int			i;
	
	for (i = 0; i < subvectorNum; i++)
	{
		int			clusterA, clusterB;
		
		/* Extract cluster indices - format depends on encoding */
		if (isShuffleEncoded && clusterNum == 16 && PQ_BATCH > 1)
		{
			/* Shuffle-encoded format */
			size_t byteIdx = PQ_SHUFFLE_INDEX(i, PQ_BATCH);
			if (i % (PQ_BATCH << 1) >= PQ_BATCH)
			{
				clusterA = codesA[byteIdx] & 0x0F;
				clusterB = codesB[byteIdx] & 0x0F;
			}
			else
			{
				clusterA = (codesA[byteIdx] >> 4) & 0x0F;
				clusterB = (codesB[byteIdx] >> 4) & 0x0F;
			}
		}
		else
		{
			/* Standard sequential format */
			if (i % 2 == 0)
			{
				clusterA = PQ_GET_HIGH_NIBBLE(codesA[i / 2]);
				clusterB = PQ_GET_HIGH_NIBBLE(codesB[i / 2]);
			}
			else
			{
				clusterA = PQ_GET_LOW_NIBBLE(codesA[i / 2]);
				clusterB = PQ_GET_LOW_NIBBLE(codesB[i / 2]);
			}
		}
		
		/* Lookup precomputed distance */
		result += sdcTable->distances[i * clusterNum * clusterNum + clusterA * clusterNum + clusterB];
	}
	
	/* Convert back to approximate float distance */
	return sdcTable->qmin + (sdcTable->qmax * result) / (255.0f * subvectorNum);
}

/*
 * Save codebook to index metapage or dedicated pages
 * For simplicity, store in a dedicated page after metapage
 */
BlockNumber
PQSaveCodebook(Relation index, PQCodebook *codebook, bool building)
{
	Buffer		buf;
	Page		page;
	GenericXLogState *state;
	Size		codebookSize = VARSIZE(codebook);
	BlockNumber blkno;
	
	/* For now, we assume codebook fits in one page */
	/* TODO: handle larger codebooks spanning multiple pages */
	if (codebookSize > BLCKSZ - MAXALIGN(SizeOfPageHeaderData) - sizeof(ItemIdData))
		ereport(ERROR,
				(errcode(ERRCODE_PROGRAM_LIMIT_EXCEEDED),
				 errmsg("PQ codebook too large to store in single page")));
	
	/* Extend index to add codebook page */
	buf = ReadBuffer(index, P_NEW);
	LockBuffer(buf, BUFFER_LOCK_EXCLUSIVE);
	
	if (building)
	{
		state = NULL;
		page = BufferGetPage(buf);
	}
	else
	{
		state = GenericXLogStart(index);
		page = GenericXLogRegisterBuffer(state, buf, GENERIC_XLOG_FULL_IMAGE);
	}
	
	PageInit(page, BufferGetPageSize(buf), 0);
	
	/* Store codebook as a single item */
	if (PageAddItem(page, (Item) codebook, codebookSize, FirstOffsetNumber, false, false) == InvalidOffsetNumber)
		elog(ERROR, "failed to add PQ codebook to page");
	
	if (building)
		MarkBufferDirty(buf);
	else
		GenericXLogFinish(state);

	blkno = BufferGetBlockNumber(buf);
	UnlockReleaseBuffer(buf);

	return blkno;
}

/*
 * Load codebook from index
 */
PQCodebook *
PQLoadCodebook(Relation index)
{
	Buffer		buf;
	Page		page;
	ItemId		itemId;
	PQCodebook *codebook;
	PQCodebook *result;
	BlockNumber blkno;
	
	/* Read codebook page */
	blkno = HnswGetCodebookBlkno(index);
	if (!BlockNumberIsValid(blkno))
		return NULL;  /* No codebook stored */
	
	buf = ReadBuffer(index, blkno);
	LockBuffer(buf, BUFFER_LOCK_SHARE);
	page = BufferGetPage(buf);
	
	if (PageGetMaxOffsetNumber(page) < FirstOffsetNumber)
	{
		UnlockReleaseBuffer(buf);
		return NULL;
	}
	
	itemId = PageGetItemId(page, FirstOffsetNumber);
	codebook = (PQCodebook *) PageGetItem(page, itemId);
	
	/* Copy to palloc'd memory */
	result = (PQCodebook *) palloc(VARSIZE(codebook));
	memcpy(result, codebook, VARSIZE(codebook));
	
	UnlockReleaseBuffer(buf);
	
	return result;
}

/*
 * Save SDC table to index pages
 */
BlockNumber
PQSaveSDCTable(Relation index, PQSDCTable *sdcTable, bool building)
{
	Buffer		buf;
	Page		page;
	GenericXLogState *state;
	Size		sdcTableSize = VARSIZE(sdcTable);
	BlockNumber blkno;
	
	/* For now, we assume SDC table fits in one page */
	/* TODO: handle larger SDC tables spanning multiple pages */
	if (sdcTableSize > BLCKSZ - MAXALIGN(SizeOfPageHeaderData) - sizeof(ItemIdData))
		ereport(ERROR,
				(errcode(ERRCODE_PROGRAM_LIMIT_EXCEEDED),
				 errmsg("PQ SDC table too large to store in single page")));
	
	/* Extend index to add SDC table page */
	buf = ReadBuffer(index, P_NEW);
	LockBuffer(buf, BUFFER_LOCK_EXCLUSIVE);
	
	if (building)
	{
		state = NULL;
		page = BufferGetPage(buf);
	}
	else
	{
		state = GenericXLogStart(index);
		page = GenericXLogRegisterBuffer(state, buf, GENERIC_XLOG_FULL_IMAGE);
	}
	
	PageInit(page, BufferGetPageSize(buf), 0);
	
	/* Store SDC table as a single item */
	if (PageAddItem(page, (Item) sdcTable, sdcTableSize, FirstOffsetNumber, false, false) == InvalidOffsetNumber)
		elog(ERROR, "failed to add PQ SDC table to page");
	
	if (building)
		MarkBufferDirty(buf);
	else
		GenericXLogFinish(state);

	blkno = BufferGetBlockNumber(buf);
	UnlockReleaseBuffer(buf);

	return blkno;
}

/*
 * Load SDC table from index
 */
PQSDCTable *
PQLoadSDCTable(Relation index, BlockNumber blkno)
{
	Buffer		buf;
	Page		page;
	ItemId		itemId;
	PQSDCTable *sdcTable;
	PQSDCTable *result;
	
	if (!BlockNumberIsValid(blkno))
		return NULL;  /* No SDC table stored */
	
	buf = ReadBuffer(index, blkno);
	LockBuffer(buf, BUFFER_LOCK_SHARE);
	page = BufferGetPage(buf);
	
	if (PageGetMaxOffsetNumber(page) < FirstOffsetNumber)
	{
		UnlockReleaseBuffer(buf);
		return NULL;
	}
	
	itemId = PageGetItemId(page, FirstOffsetNumber);
	sdcTable = (PQSDCTable *) PageGetItem(page, itemId);
	
	/* Copy to palloc'd memory */
	result = (PQSDCTable *) palloc(VARSIZE(sdcTable));
	memcpy(result, sdcTable, VARSIZE(sdcTable));
	
	UnlockReleaseBuffer(buf);
	
	return result;
}
