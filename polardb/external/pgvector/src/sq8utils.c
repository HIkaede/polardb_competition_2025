#include "postgres.h"
#include "sq8utils.h"
#include "halfvec.h"
#include <math.h>
#include <string.h>
#include <immintrin.h>

#if defined(USE_TARGET_CLONES)
#define VECTOR_TARGET_CLONES __attribute__((target_clones("default", "avx2", "avx512f", "fma")))
#else
#define VECTOR_TARGET_CLONES
#endif

VECTOR_TARGET_CLONES void
QuantizeVector(Vector * v, VectorSQ8 * out)
{
	int			dim = v->dim;
	float	   *x = v->x;
	float		min = x[0];
	float		max = x[0];
	float		diff;
	float		scale;
	int			i;
	int64_t		sum_q_u8 = 0;
	int64_t		sum_q_sq = 0;

	/* Find min and max */
	for (i = 1; i < dim; i++)
	{
		min = Min(min, x[i]);
		max = Max(max, x[i]);
	}

	diff = max - min;
	scale = (diff == 0.0f) ? 0.0f : (diff / 255.0f);

	out->dim = dim;
	out->unused = 1;
	out->min = min;
	out->scale = scale;
	SET_VARSIZE(out, VECTOR_SQ8_SIZE(dim));

	/* Quantize and accumulate statistics */
	if (diff == 0)
	{
		for (i = 0; i < dim; i++)
		{
			out->data[i] = 0;
			sum_q_u8 += 0;
			sum_q_sq += 0;
		}
	}
	else
	{
		float		inv_diff = 1.0f / diff;

		for (i = 0; i < dim; i++)
		{
			uint8		q_u8 = (uint8) ((x[i] - min) * inv_diff * 255.0f);

			out->data[i] = q_u8;
			sum_q_u8 += q_u8;
			sum_q_sq += (int64_t) q_u8 * q_u8;
		}
	}

	/* Precompute term_a = ||A||^2 using the formula:
	 * ||A||^2 = dim * min^2 + scale^2 * sum(q^2) + 2 * min * scale * sum(q)
	 */
	out->sum_q_u8 = (int32) sum_q_u8;
	out->term_a = (float) dim * min * min +
		scale * scale * (float) sum_q_sq +
		2.0f * min * scale * (float) sum_q_u8;
}


/*
 * QuantizeVectorDB - Preprocess database vector for AVX-512 VNNI
 *
 * This function:
 * 1. Quantizes a float vector to uint8 (0-255)
 * 2. Converts uint8 to signed int8 by subtracting 128 (stored as int8)
 * 3. Pads to multiple of 64 bytes with zeros for aligned SIMD operations
 * 4. Precomputes metadata: min, scale, term_a (||A||^2), sum_q_u8
 *
 * Supports any dimension size, rounds up to multiple of 64
 */
VECTOR_TARGET_CLONES void
QuantizeVectorDB(Vector * v, VectorSQ8_DB * out)
{
	int			i;
	int			dim = v->dim;
	int			physical_dim = PHYSICAL_DIM_FOR(dim);
	float		min_val, max_val, diff, scale;
	float	   *x = v->x;
	int64_t		sum_q_u8 = 0;
	int64_t		sum_q_sq = 0;

	/* Validate dimension */
	if (dim <= 0 || physical_dim > MAX_PHYSICAL_DIM)
		elog(ERROR, "QuantizeVectorDB: invalid dimension %d (physical would be %d, max %d)",
			 dim, physical_dim, MAX_PHYSICAL_DIM);

	/* Find min and max */
	min_val = max_val = x[0];
	for (i = 1; i < dim; i++)
	{
		if (x[i] < min_val)
			min_val = x[i];
		if (x[i] > max_val)
			max_val = x[i];
	}

	diff = max_val - min_val;
	scale = (diff == 0.0f) ? 0.0f : (diff / 255.0f);

	/* Quantize and convert to signed int8 */
	if (diff == 0.0f)
	{
		/* All values are the same - store as zeros */
		for (i = 0; i < dim; i++)
		{
			out->data[i] = 0;  /* 0 in int8 represents 128 in uint8 */
			sum_q_u8 += 128;   /* Original uint8 value is 128 */
			sum_q_sq += 128 * 128;
		}
	}
	else
	{
		diff = 255.0f / diff;

		for (i = 0; i < dim; i++)
		{
			/* Quantize to uint8 (0-255) */
			int			q_u8 = (int) ((x[i] - min_val) * diff + 0.5f);

			/* Clamp to [0, 255] */
			if (q_u8 < 0)
				q_u8 = 0;
			else if (q_u8 > 255)
				q_u8 = 255;

			/* Store as signed int8 (subtract 128) */
			out->data[i] = (int8_t) (q_u8 ^ 0x80);

			/* Accumulate statistics using original uint8 value */
			sum_q_u8 += q_u8;
			sum_q_sq += q_u8 * q_u8;
		}
	}

	/* Pad remaining bytes to physical_dim with zeros */
	memset(&out->data[dim], 0, physical_dim - dim);

	/* Compute term_a = ||A||^2 using the formula:
	 * ||A||^2 = dim * min^2 + scale^2 * sum(q^2) + 2 * min * scale * sum(q)
	 */
	out->min_val = min_val;
	out->scale = scale;
	out->sum_q_u8 = (int32_t) sum_q_u8;
	out->term_a = (float) dim * min_val * min_val +
		scale * scale * (float) sum_q_sq +
		2.0f * min_val * scale * (float) sum_q_u8;

	/* Set varlena header and metadata */
	SET_VARSIZE(out, VECTOR_SQ8_DB_SIZE(dim));
	out->dim = dim;
	out->unused = 0;
}

/*
 * PrepareQueryVector - Prepare query vector for AVX-512 VNNI
 *
 * This function:
 * 1. Quantizes a float vector to uint8 (0-255) - stays as uint8
 * 2. Pads to multiple of 64 bytes with zeros
 * 3. Precomputes metadata: min, scale, term_b (||B||^2), sum_q_u8, offset_correction
 *
 * Supports any dimension size, rounds up to multiple of 64
 */
VECTOR_TARGET_CLONES void
PrepareQueryVector(Vector * v, VectorSQ8_Query * out)
{
	int			i;
	int			dim = v->dim;
	int			physical_dim = PHYSICAL_DIM_FOR(dim);
	float		min_val, max_val, diff, scale;
	float	   *x = v->x;
	int64_t		sum_q_u8 = 0;
	int64_t		sum_q_sq = 0;

	/* Validate dimension */
	if (dim <= 0 || physical_dim > MAX_PHYSICAL_DIM)
		elog(ERROR, "PrepareQueryVector: invalid dimension %d (physical would be %d, max %d)",
			 dim, physical_dim, MAX_PHYSICAL_DIM);

	/* Find min and max */
	min_val = max_val = x[0];
	for (i = 1; i < dim; i++)
	{
		if (x[i] < min_val)
			min_val = x[i];
		if (x[i] > max_val)
			max_val = x[i];
	}

	diff = max_val - min_val;
	scale = (diff == 0.0f) ? 0.0f : (diff / 255.0f);

	/* Quantize to uint8 */
	if (diff == 0.0f)
	{
		/* All values are the same */
		for (i = 0; i < dim; i++)
		{
			out->data[i] = 128;
			sum_q_u8 += 128;
			sum_q_sq += 128 * 128;
		}
	}
	else
	{
		diff = 255.0f / diff;

		for (i = 0; i < dim; i++)
		{
			/* Quantize to uint8 (0-255) */
			int			q_u8 = (int) ((x[i] - min_val) * diff + 0.5f);

			/* Clamp to [0, 255] */
			if (q_u8 < 0)
				q_u8 = 0;
			else if (q_u8 > 255)
				q_u8 = 255;

			/* Store as uint8 */
			out->data[i] = (uint8_t) q_u8;

			/* Accumulate statistics */
			sum_q_u8 += q_u8;
			sum_q_sq += q_u8 * q_u8;
		}
	}

	/* Pad remaining bytes to physical_dim with zeros */
	memset(&out->data[dim], 0, physical_dim - dim);

	/* Compute term_b = ||B||^2 */
	out->dim = dim;
	out->unused = 0;
	out->min_val = min_val;
	out->scale = scale;
	out->sum_q_u8 = (int32_t) sum_q_u8;
	out->term_b = (float) dim * min_val * min_val +
		scale * scale * (float) sum_q_sq +
		2.0f * min_val * scale * (float) sum_q_u8;

	/* Precompute offset correction for VNNI: 128 * sum(q_B) */
	out->offset_correction = 128 * out->sum_q_u8;
}

/*
 * L2SquaredDistanceVNNI - Compute L2 distance using AVX-512 VNNI
 *
 * Uses the formula: D^2 = ||A||^2 + ||B||^2 - 2(A·B)
 * Where A·B is computed using VNNI integer dot product with corrections
 *
 * Supports variable dimensions (must be >= 64, rounded to multiple of 64)
 */
float
L2SquaredDistanceVNNI(const VectorSQ8_DB * db, const VectorSQ8_Query * query)
{
	__m512i		sum = _mm512_setzero_si512();
	const __m512i *qptr = (const __m512i *) query->data;
	const __m512i *dptr = (const __m512i *) db->data;
	int			dim = db->dim;
	int			num_blocks = (dim + VNNI_BLOCK_SIZE - 1) / VNNI_BLOCK_SIZE;
	int			i;
	int 		true_int_dot;
	float 		mixed, real_dot, dist_sq;

	/*
	 * Process data in 64-byte blocks using AVX-512 VNNI
	 * Each iteration processes one 64-byte block = 64 dimensions
	 * _mm512_dpbusd_epi32(src, unsigned_vec, signed_vec) computes:
	 * dst[i] = src[i] + sum(unsigned[4*i+j] * signed[4*i+j] for j in 0..3)
	 */
	for (i = 0; i < num_blocks; i++)
	{
		__m512i		q = _mm512_loadu_si512(qptr);
		__m512i		d = _mm512_loadu_si512(dptr);

		sum = _mm512_dpbusd_epi32(sum, q, d);

		qptr++;
		dptr++;
	}

	/*
	 * Compute true integer dot product:
	 * true_dot = vnni_result + offset_correction
	 *
	 * vnni_result = sum((q_A - 128) * q_B) = sum(q_A * q_B) - 128 * sum(q_B)
	 * offset_correction = 128 * sum(q_B)
	 * Therefore: true_dot = sum(q_A * q_B)
	 */
	true_int_dot = _mm512_reduce_add_epi32(sum) + query->offset_correction;

	/*
	 * Compute mixed correction term:
	 * mixed = dim * min_A * min_B + min_A * scale_B * sum(q_B) + min_B * scale_A * sum(q_A)
	 */
	mixed = (float) dim * db->min_val * query->min_val +
	db->min_val * query->scale * (float) query->sum_q_u8 +
	query->min_val * db->scale * (float) db->sum_q_u8;

	/* Compute real dot product in float */
	real_dot = mixed + db->scale * query->scale * (float) true_int_dot;

	/* Final distance: D^2 = term_a + term_b - 2 * (A·B) */
	dist_sq = db->term_a + query->term_b - 2.0f * real_dot;

	/* Ensure non-negative (handle numerical errors) */
	return (dist_sq > 0.0f) ? dist_sq : 0.0f;
}


/*
 * L2SquaredDistanceSQ8 - Optimized version using precomputed metadata
 *
 * Uses precomputed term_a, scale, and sum_q_u8 from VectorSQ8 structures
 */
float
L2SquaredDistanceSQ8(VectorSQ8 * a, VectorSQ8 * b)
{
	int			dim = a->dim;
	float 		mixed, dist_sq;
	int			physical_dim = PHYSICAL_DIM_FOR(dim);

	if (dim >= MIN_DIM_FOR_VNNI && physical_dim <= MAX_PHYSICAL_DIM)
	{
		VectorSQ8_DB db_vec;
		VectorSQ8_Query query_vec;
		int			i;
		
		/* Prepare database vector (convert uint8 to int8 with -128 offset) */
		for (i = 0; i < dim; i++)
			db_vec.data[i] = (int8_t) (a->data[i] ^ 0x80);

		/* Pad remaining bytes to physical_dim with zeros */
		memset(&db_vec.data[dim], 0, physical_dim - dim);

		/* Use precomputed metadata from VectorSQ8 */
		db_vec.dim = dim;
		db_vec.min_val = a->min;
		db_vec.scale = a->scale;
		db_vec.sum_q_u8 = a->sum_q_u8;
		db_vec.term_a = a->term_a;

		/* Use precomputed metadata from VectorSQ8 */
		query_vec.dim = dim;
		query_vec.min_val = b->min;
		query_vec.scale = b->scale;
		query_vec.sum_q_u8 = b->sum_q_u8;
		query_vec.term_b = b->term_a;  /* term_b = ||B||^2, same as term_a */
		query_vec.offset_correction = 128 * b->sum_q_u8;
		query_vec.data = b->data;  /* point to original uint8 data */

		/* Use AVX-512 VNNI optimized distance calculation */
		return L2SquaredDistanceVNNI(&db_vec, &query_vec);
	}

	/* Scalar fallback for dimension (< 64 or > 256) or when VNNI not available
	* Use the formula: D^2 = ||A||^2 + ||B||^2 - 2(A·B)
	* where ||A||^2 and ||B||^2 are precomputed as term_a
	*/
	{
		float	dot;
		int		i;

		/* Compute dot product using integer arithmetic */
		long long	sum_qa = a->sum_q_u8;
		long long	sum_qb = b->sum_q_u8;
		long long	sum_qa_qb = 0;

		for (i = 0; i < dim; i++)
			sum_qa_qb += (int) a->data[i] * (int) b->data[i];

		/* Compute real dot product: A·B = mixed_terms + scale_a * scale_b * sum(qa * qb) */
		mixed = (float)dim * a->min * b->min +
				a->min * b->scale * (float)sum_qb +
				b->min * a->scale * (float)sum_qa;

		dot = mixed + a->scale * b->scale * (float) sum_qa_qb;

		/* D^2 = term_a + term_b - 2 * dot */
		dist_sq = a->term_a + b->term_a - 2.0f * dot;

		return (dist_sq > 0.0f) ? dist_sq : 0.0f;
	}
}

/*
 * L2SquaredDistanceSQ8ToVector - Distance between SQ8 and float vector
 *
 * Uses precomputed scale from VectorSQ8
 * 
 * This function should not be used. Cause all vectors are quantized.
 */
float
L2SquaredDistanceSQ8ToVector(VectorSQ8 * a, Vector * b)
{
	float		sum = 0.0;
	int			dim = a->dim;
	int			i;

	/* Use precomputed scale from VectorSQ8 */
	for (i = 0; i < dim; i++)
	{
		float		val_a = a->min + (float) a->data[i] * a->scale;
		float		diff = val_a - b->x[i];

		sum += diff * diff;
	}

	return sum;
}

/*
 * InnerProductSQ8 - Inner product using precomputed metadata
 *
 * Formula: A·B = dim*min_a*min_b + min_a*scale_b*sum(qb) +
 *                min_b*scale_a*sum(qa) + scale_a*scale_b*sum(qa*qb)
 */
float
InnerProductSQ8(VectorSQ8 * a, VectorSQ8 * b)
{
	long long	sum_qa_qb = 0;
	int			i;

	/* Compute integer dot product */
	for (i = 0; i < a->dim; i++)
		sum_qa_qb += (int) a->data[i] * (int) b->data[i];

	/* Use precomputed sum_q_u8 and scale */
	return (float) a->dim * a->min * b->min +
		a->min * b->scale * (float) b->sum_q_u8 +
		b->min * a->scale * (float) a->sum_q_u8 +
		a->scale * b->scale * (float) sum_qa_qb;
}

/*
 * InnerProductSQ8ToVector - Inner product between SQ8 and float vector
 */
float
InnerProductSQ8ToVector(VectorSQ8 * a, Vector * b)
{
	float		sum = 0.0;
	int			i;

	/* Use precomputed scale from VectorSQ8 */
	for (i = 0; i < a->dim; i++)
	{
		float		val_a = a->min + (float) a->data[i] * a->scale;
		sum += val_a * b->x[i];
	}

	return sum;
}

/*
 * CosineDistanceSQ8 - Cosine distance using precomputed metadata
 *
 * Formula: distance = 1 - (A·B) / (||A|| * ||B||)
 * where ||A||^2 is precomputed as term_a
 */
float
CosineDistanceSQ8(VectorSQ8 * a, VectorSQ8 * b)
{
	long long	sum_qa_qb = 0;
	int			i;
	float		dot;
	float		similarity;

	/* Compute integer dot product */
	for (i = 0; i < a->dim; i++)
		sum_qa_qb += (int) a->data[i] * (int) b->data[i];

	/* Compute real dot product using precomputed metadata */
	dot = (float) a->dim * a->min * b->min +
		a->min * b->scale * (float) b->sum_q_u8 +
		b->min * a->scale * (float) a->sum_q_u8 +
		a->scale * b->scale * (float) sum_qa_qb;

	/* norm_a = ||A||^2 = term_a (precomputed), norm_b = term_a of b */
	similarity = dot / (sqrtf(a->term_a) * sqrtf(b->term_a));

	/* Keep in range */
	if (similarity > 1)
		similarity = 1.0;
	else if (similarity < -1)
		similarity = -1.0;

	return 1.0f - similarity;
}

/*
 * CosineDistanceSQ8ToVector - Cosine distance between SQ8 and float vector
 *
 * Uses precomputed term_a (norm squared) from VectorSQ8
 */
float
CosineDistanceSQ8ToVector(VectorSQ8 * a, Vector * b)
{
	float		dot = 0.0;
	float		norm_b = 0.0;
	int			i;
	float		similarity;

	/* Use precomputed scale from VectorSQ8 */
	for (i = 0; i < a->dim; i++)
	{
		float		val_a = a->min + (float) a->data[i] * a->scale;
		float		val_b = b->x[i];

		dot += val_a * val_b;
		norm_b += val_b * val_b;
	}

	/* Use precomputed norm_a (term_a) */
	similarity = dot / (sqrtf(a->term_a) * sqrtf(norm_b));

	/* Keep in range */
	if (similarity > 1)
		similarity = 1.0;
	else if (similarity < -1)
		similarity = -1.0;

	return 1.0f - similarity;
}
