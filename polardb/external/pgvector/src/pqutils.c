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
	pq->subvectorNum = subvectorNum;
	
	codes = pq->codes;
	
	/* Encode each subvector */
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
		
		/* Pack two cluster indices into one byte (4-bit each) */
		if (i % 2 == 0)
			codes[i / 2] = (bestCluster & 0x0F) << 4;
		else
			codes[i / 2] |= (bestCluster & 0x0F);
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
	pq->subvectorNum = subvectorNum;
	
	codes = pq->codes;
	
	/* Encode each subvector */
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
		
		/* Pack two cluster indices into one byte */
		if (i % 2 == 0)
			codes[i / 2] = (bestCluster & 0x0F) << 4;
		else
			codes[i / 2] |= (bestCluster & 0x0F);
	}
	
	return pq;
}

/*
 * Compute distance table for a query vector
 * This precomputes distances from query to all centroids
 */
PQDistTable *
PQComputeDistTable(Vector *query, PQCodebook *codebook)
{
	PQDistTable *distTable;
	int			dim = query->dim;
	int			subvectorNum = codebook->subvectorNum;
	int			subvectorDim = codebook->subvectorDim;
	int			clusterNum = codebook->clusterNum;
	int			tableSize;
	int			i, j;
	
	if (dim != codebook->dim)
		ereport(ERROR,
				(errcode(ERRCODE_INVALID_PARAMETER_VALUE),
				 errmsg("query dimension %d does not match codebook dimension %d",
						dim, codebook->dim)));
	
	tableSize = PQ_DIST_TABLE_SIZE(subvectorNum, clusterNum);
	distTable = (PQDistTable *) palloc(tableSize);
	distTable->subvectorNum = subvectorNum;
	distTable->clusterNum = clusterNum;
	
	/* Compute distance from query subvector to each centroid */
	for (i = 0; i < subvectorNum; i++)
	{
		for (j = 0; j < clusterNum; j++)
		{
			distTable->distances[i * clusterNum + j] =
				ComputeL2Squared(&query->x[i * subvectorDim],
								 &codebook->centroids[j * dim + i * subvectorDim],
								 subvectorDim);
		}
	}
	
	return distTable;
}

/*
 * Compute distance table for a half vector query
 */
PQDistTable *
PQComputeDistTableHalfVec(HalfVector *query, PQCodebook *codebook)
{
	PQDistTable *distTable;
	int			dim = query->dim;
	int			subvectorNum = codebook->subvectorNum;
	int			subvectorDim = codebook->subvectorDim;
	int			clusterNum = codebook->clusterNum;
	int			tableSize;
	int			i, j, k;
	
	if (dim != codebook->dim)
		ereport(ERROR,
				(errcode(ERRCODE_INVALID_PARAMETER_VALUE),
				 errmsg("query dimension %d does not match codebook dimension %d",
						dim, codebook->dim)));
	
	tableSize = PQ_DIST_TABLE_SIZE(subvectorNum, clusterNum);
	distTable = (PQDistTable *) palloc(tableSize);
	distTable->subvectorNum = subvectorNum;
	distTable->clusterNum = clusterNum;
	
	/* Compute distance from query subvector to each centroid */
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
			distTable->distances[i * clusterNum + j] = dist;
		}
	}
	
	return distTable;
}

/*
 * Compute L2 squared distance using precomputed distance table (ADC)
 * This is the main search-time distance function
 */
float
PQL2SquaredDistance(VectorPQ *a, PQDistTable *distTable)
{
	float		result = 0.0f;
	int			subvectorNum = a->subvectorNum;
	int			clusterNum = distTable->clusterNum;
	uint8	   *codes = a->codes;
	int			i;
	
	for (i = 0; i < subvectorNum; i++)
	{
		int			clusterIdx;
		
		/* Extract cluster index (4-bit) */
		if (i % 2 == 0)
			clusterIdx = PQ_GET_HIGH_NIBBLE(codes[i / 2]);
		else
			clusterIdx = PQ_GET_LOW_NIBBLE(codes[i / 2]);
		
		/* Look up precomputed distance */
		result += distTable->distances[i * clusterNum + clusterIdx];
	}
	
	return result;
}

/*
 * Compute L2 squared distance between two PQ encoded vectors (SDC)
 * This requires the codebook to reconstruct and compare
 */
float
PQL2SquaredDistancePQ(VectorPQ *a, VectorPQ *b, PQCodebook *codebook)
{
	float		result = 0.0f;
	int			subvectorNum = a->subvectorNum;
	int			subvectorDim = codebook->subvectorDim;
	int			dim = codebook->dim;
	uint8	   *codesA = a->codes;
	uint8	   *codesB = b->codes;
	int			i;
	
	for (i = 0; i < subvectorNum; i++)
	{
		int			clusterA, clusterB;
		
		/* Extract cluster indices */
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
		
		/* Compute distance between centroids */
		result += ComputeL2Squared(&codebook->centroids[clusterA * dim + i * subvectorDim],
								   &codebook->centroids[clusterB * dim + i * subvectorDim],
								   subvectorDim);
	}
	
	return result;
}

/*
 * Rerank: compute exact L2 distance by reconstructing vector
 */
float
PQRerankL2Distance(VectorPQ *pq, Vector *originalQuery, PQCodebook *codebook)
{
	float		result = 0.0f;
	int			dim = codebook->dim;
	int			subvectorNum = codebook->subvectorNum;
	int			subvectorDim = codebook->subvectorDim;
	uint8	   *codes = pq->codes;
	int			i, k;
	
	for (i = 0; i < subvectorNum; i++)
	{
		int			clusterIdx;
		
		/* Extract cluster index */
		if (i % 2 == 0)
			clusterIdx = PQ_GET_HIGH_NIBBLE(codes[i / 2]);
		else
			clusterIdx = PQ_GET_LOW_NIBBLE(codes[i / 2]);
		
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
 */
float
PQSDCDistance(VectorPQ *a, VectorPQ *b, PQSDCTable *sdcTable)
{
	uint32		result = 0;
	int			subvectorNum = a->subvectorNum;
	int			clusterNum = sdcTable->clusterNum;
	uint8	   *codesA = a->codes;
	uint8	   *codesB = b->codes;
	int			i;
	
	for (i = 0; i < subvectorNum; i++)
	{
		int			clusterA, clusterB;
		
		/* Extract cluster indices (4-bit each) */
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
