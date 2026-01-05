/*-------------------------------------------------------------------------
 *
 * bqutils.c
 *	  Binary Quantization utility functions for HNSW index
 *
 * This file implements functions for converting floating-point vectors
 * to binary signatures and computing Hamming distances between them.
 *
 *-------------------------------------------------------------------------
 */
#include "postgres.h"

#include "bqutils.h"
#include "halfutils.h"

/*
 * VectorToBinarySignature
 *
 * Convert a float vector to a binary signature where each bit represents
 * the sign of the corresponding dimension: 1 if positive (> 0), 0 otherwise.
 *
 * The function processes dimensions in blocks of 64 for efficient bit packing.
 * For dimensions not divisible by 64, the remaining bits in the final uint64
 * block are zero-padded.
 */
void
VectorToBinarySignature(const float *vector, int dim, uint64 *out_code)
{
	int			num_blocks = BQ_BLOCKS_FOR_DIM(dim);
	int			i;

	/* Process complete blocks of 64 dimensions */
	for (i = 0; i < num_blocks; i++)
	{
		uint64		block = 0;
		int			block_start = i * 64;
		int			block_end = Min(block_start + 64, dim);
		int			j;

		for (j = block_start; j < block_end; j++)
		{
			if (vector[j] > 0.0f)
			{
				/* Set bit at position (j - block_start) */
				block |= ((uint64) 1 << (j - block_start));
			}
		}

		out_code[i] = block;
	}
}

/*
 * HammingDistance
 *
 * Compute the Hamming distance between two binary codes.
 * The Hamming distance is the number of positions at which the
 * corresponding bits differ.
 *
 * Uses __builtin_popcountl for efficient bit counting when available.
 */
int
HammingDistance(const uint64 *code_a, const uint64 *code_b, int num_blocks)
{
	int			distance = 0;
	int			i;

	for (i = 0; i < num_blocks; i++)
	{
		uint64		xor_result = code_a[i] ^ code_b[i];

		/*
		 * Use __builtin_popcountl for efficient popcount.
		 * This is available on GCC and Clang.
		 */
#if defined(HAVE__BUILTIN_POPCOUNT) && defined(HAVE_LONG_INT_64)
		distance += __builtin_popcountl(xor_result);
#elif defined(HAVE__BUILTIN_POPCOUNT) && defined(HAVE_LONG_LONG_INT_64)
		distance += __builtin_popcountll(xor_result);
#else
		/* Fallback: count bits manually */
		while (xor_result)
		{
			distance += xor_result & 1;
			xor_result >>= 1;
		}
#endif
	}

	return distance;
}

/*
 * HalfVectorToBinarySignature
 *
 * Convert a HalfVector to a binary signature where each bit represents
 * the sign of the corresponding dimension: 1 if positive (> 0), 0 otherwise.
 *
 * The function processes dimensions in blocks of 64 for efficient bit packing.
 * For dimensions not divisible by 64, the remaining bits in the final uint64
 * block are zero-padded.
 */
void
HalfVectorToBinarySignature(const HalfVector *vector, uint64 *out_code)
{
	int			dim = vector->dim;
	int			num_blocks = BQ_BLOCKS_FOR_DIM(dim);
	int			i;

	/* Process complete blocks of 64 dimensions */
	for (i = 0; i < num_blocks; i++)
	{
		uint64		block = 0;
		int			block_start = i * 64;
		int			block_end = Min(block_start + 64, dim);
		int			j;

		for (j = block_start; j < block_end; j++)
		{
			float		val = HalfToFloat4(vector->x[j]);
			
			if (val > 0.0f)
			{
				/* Set bit at position (j - block_start) */
				block |= ((uint64) 1 << (j - block_start));
			}
		}

		out_code[i] = block;
	}
}
