/*-------------------------------------------------------------------------
 *
 * bqutils.h
 *	  Binary Quantization utility functions for HNSW index
 *
 * Binary Quantization (BQ) converts floating-point vectors into compact
 * binary codes where each bit represents the sign of a dimension
 * (1 if positive, 0 otherwise). This enables fast Hamming distance
 * calculations to filter unlikely candidates during HNSW search.
 *
 *-------------------------------------------------------------------------
 */
#ifndef BQUTILS_H
#define BQUTILS_H

#include "postgres.h"
#include "halfvec.h"

/*
 * Number of uint64 blocks needed to store a binary fingerprint for a given
 * dimension. Each uint64 stores 64 bits (one per dimension).
 */
#define BQ_BLOCKS_FOR_DIM(dim) (((dim) + 63) / 64)

/*
 * Size in bytes for BQ fingerprint storage for a given dimension.
 */
#define BQ_FINGERPRINT_SIZE(dim) (BQ_BLOCKS_FOR_DIM(dim) * sizeof(uint64))

/*
 * Convert a float vector to binary signature.
 * Each bit represents sign: 1 if x[i] > 0, 0 otherwise.
 *
 * @param vector    Input float array
 * @param dim       Number of dimensions
 * @param out_code  Output uint64 array (must have BQ_BLOCKS_FOR_DIM(dim) elements)
 */
extern void VectorToBinarySignature(const float *vector, int dim, uint64 *out_code);

/*
 * Convert a half vector to binary signature.
 * Each bit represents sign: 1 if x[i] > 0, 0 otherwise.
 *
 * @param vector    Input HalfVector
 * @param out_code  Output uint64 array (must have BQ_BLOCKS_FOR_DIM(dim) elements)
 */
extern void HalfVectorToBinarySignature(const HalfVector *vector, uint64 *out_code);

/*
 * Compute Hamming distance between two binary codes.
 *
 * @param code_a      First binary code
 * @param code_b      Second binary code
 * @param num_blocks  Number of uint64 blocks
 * @return            Total number of differing bits
 */
extern int HammingDistance(const uint64 *code_a, const uint64 *code_b, int num_blocks);

/*
 * Check if BQ filtering should skip this neighbor.
 *
 * @param query_bq     Query vector's binary signature
 * @param neighbor_bq  Neighbor's binary signature
 * @param num_blocks   Number of uint64 blocks
 * @param threshold    Maximum Hamming distance to accept
 * @return             true if neighbor should be skipped
 */
static inline bool
BqShouldSkipNeighbor(const uint64 *query_bq, const uint64 *neighbor_bq,
					 int num_blocks, int threshold)
{
	return HammingDistance(query_bq, neighbor_bq, num_blocks) > threshold;
}

#endif							/* BQUTILS_H */
