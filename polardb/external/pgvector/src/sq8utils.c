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

void
QuantizeVector(Vector * v, VectorSQ8 * out)
{
	int			dim = v->dim;
	float	   *x = v->x;
	float		min = x[0];
	float		max = x[0];
	float		diff;
	int			i;

	for (i = 1; i < dim; i++)
	{
		min = Min(min, x[i]);
		max = Max(max, x[i]);
	}

	diff = max - min;
	out->dim = dim;
	out->unused = 1;
	out->min = min;
	out->diff = diff;
	SET_VARSIZE(out, VECTOR_SQ8_SIZE(dim));

	if (diff == 0)
	{
		for (i = 0; i < dim; i++)
			out->data[i] = 0;
	}
	else
	{
		float		inv_diff = 1.0f / diff;

		for (i = 0; i < dim; i++)
			out->data[i] = (uint8) ((x[i] - min) * inv_diff * 255.0f);
	}
}

VECTOR_TARGET_CLONES static float
L2SquaredDistanceSQ8Impl(int dim, uint8 *ax, uint8 *bx, float min_a, float diff_a, float min_b, float diff_b)
{
	/* Fast path for vectors >= 64 dimensions using AVX-512 VNNI */
	if (dim >= MIN_DIM_FOR_VNNI)
	{
		VectorSQ8_DB db_vec;
		VectorSQ8_Query query_vec;
		int			i;
		int			physical_dim = PHYSICAL_DIM_FOR(dim);
		float		scale_a = diff_a / 255.0f;
		float		scale_b = diff_b / 255.0f;
		int64_t		sum_qa = 0, sum_qa_sq = 0;
		int64_t		sum_qb = 0, sum_qb_sq = 0;

		/* Prepare database vector (convert uint8 to int8 with -128 offset) */
		for (i = 0; i < dim; i++)
		{
			db_vec.data[i] = (int8_t) (ax[i] - 128);
			sum_qa += ax[i];
			sum_qa_sq += (int) ax[i] * (int) ax[i];
		}
		/* Pad remaining bytes to physical_dim with zeros */
		memset(&db_vec.data[dim], 0, physical_dim - dim);

		db_vec.dim = dim;
		db_vec.min_val = min_a;
		db_vec.scale = scale_a;
		db_vec.sum_q_u8 = (int32_t) sum_qa;
		db_vec.term_a = (float) dim * min_a * min_a +
			scale_a * scale_a * (float) sum_qa_sq +
			2.0f * min_a * scale_a * (float) sum_qa;

		/* Prepare query vector (keep as uint8) */
		memcpy(query_vec.data, bx, dim);
		/* Pad remaining bytes */
		memset(&query_vec.data[dim], 0, physical_dim - dim);

		for (i = 0; i < dim; i++)
		{
			sum_qb += bx[i];
			sum_qb_sq += (int) bx[i] * (int) bx[i];
		}

		query_vec.dim = dim;
		query_vec.min_val = min_b;
		query_vec.scale = scale_b;
		query_vec.sum_q_u8 = (int32_t) sum_qb;
		query_vec.term_b = (float) dim * min_b * min_b +
			scale_b * scale_b * (float) sum_qb_sq +
			2.0f * min_b * scale_b * (float) sum_qb;
		query_vec.offset_correction = 128 * query_vec.sum_q_u8;

		/* Use AVX-512 VNNI optimized distance calculation */
		return L2SquaredDistanceVNNI(&db_vec, &query_vec);
	}

	/* Scalar fallback for small dimensions (< 64) or when VNNI not available */
	{
		float		sum = 0.0;
		float		scale_a = diff_a / 255.0f;
		float		scale_b = diff_b / 255.0f;
		int			i;

		for (i = 0; i < dim; i++)
		{
			float		val_a = min_a + (float) ax[i] * scale_a;
			float		val_b = min_b + (float) bx[i] * scale_b;
			float		diff = val_a - val_b;

			sum += diff * diff;
		}

		return sum;
	}
}

float
L2SquaredDistanceSQ8(VectorSQ8 * a, VectorSQ8 * b)
{
	return L2SquaredDistanceSQ8Impl(a->dim, a->data, b->data, a->min, a->diff, b->min, b->diff);
}

VECTOR_TARGET_CLONES static float
L2SquaredDistanceSQ8ToVectorImpl(int dim, uint8 *ax, float *bx, float min_a, float diff_a)
{
	float		sum = 0.0;
	float		scale_a = diff_a / 255.0f;
	int			i;

	for (i = 0; i < dim; i++)
	{
		float		val_a = min_a + (float) ax[i] * scale_a;
		float		diff = val_a - bx[i];

		sum += diff * diff;
	}

	return sum;
}

float
L2SquaredDistanceSQ8ToVector(VectorSQ8 * a, Vector * b)
{
	return L2SquaredDistanceSQ8ToVectorImpl(a->dim, a->data, b->x, a->min, a->diff);
}

VECTOR_TARGET_CLONES static float
InnerProductSQ8Impl(int dim, uint8 *ax, uint8 *bx, float min_a, float diff_a, float min_b, float diff_b)
{
	float		scale_a = diff_a / 255.0f;
	float		scale_b = diff_b / 255.0f;
	long long	sum_qa = 0;
	long long	sum_qb = 0;
	long long	sum_qa_qb = 0;
	int			i;

	for (i = 0; i < dim; i++)
	{
		sum_qa += ax[i];
		sum_qb += bx[i];
		sum_qa_qb += (int) ax[i] * (int) bx[i];
	}

	return (float) dim * min_a * min_b +
		min_a * scale_b * (float) sum_qb +
		min_b * scale_a * (float) sum_qa +
		scale_a * scale_b * (float) sum_qa_qb;
}

float
InnerProductSQ8(VectorSQ8 * a, VectorSQ8 * b)
{
	return InnerProductSQ8Impl(a->dim, a->data, b->data, a->min, a->diff, b->min, b->diff);
}

VECTOR_TARGET_CLONES static float
InnerProductSQ8ToVectorImpl(int dim, uint8 *ax, float *bx, float min_a, float diff_a)
{
	float		sum = 0.0;
	float		scale_a = diff_a / 255.0f;
	int			i;

	for (i = 0; i < dim; i++)
	{
		float		val_a = min_a + (float) ax[i] * scale_a;

		sum += val_a * bx[i];
	}

	return sum;
}

float
InnerProductSQ8ToVector(VectorSQ8 * a, Vector * b)
{
	return InnerProductSQ8ToVectorImpl(a->dim, a->data, b->x, a->min, a->diff);
}

VECTOR_TARGET_CLONES static float
CosineDistanceSQ8Impl(int dim, uint8 *ax, uint8 *bx, float min_a, float diff_a, float min_b, float diff_b)
{
	float		scale_a = diff_a / 255.0f;
	float		scale_b = diff_b / 255.0f;
	long long	sum_qa = 0;
	long long	sum_qb = 0;
	long long	sum_qa_qb = 0;
	long long	sum_qa_sq = 0;
	long long	sum_qb_sq = 0;
	int			i;
	float		dot;
	float		norm_a;
	float		norm_b;
	float		similarity;

	for (i = 0; i < dim; i++)
	{
		sum_qa += ax[i];
		sum_qb += bx[i];
		sum_qa_qb += (int) ax[i] * (int) bx[i];
		sum_qa_sq += (int) ax[i] * (int) ax[i];
		sum_qb_sq += (int) bx[i] * (int) bx[i];
	}

	dot = (float) dim * min_a * min_b +
		min_a * scale_b * (float) sum_qb +
		min_b * scale_a * (float) sum_qa +
		scale_a * scale_b * (float) sum_qa_qb;

	norm_a = (float) dim * min_a * min_a +
		2.0f * min_a * scale_a * (float) sum_qa +
		scale_a * scale_a * (float) sum_qa_sq;

	norm_b = (float) dim * min_b * min_b +
		2.0f * min_b * scale_b * (float) sum_qb +
		scale_b * scale_b * (float) sum_qb_sq;

	similarity = dot / (sqrtf(norm_a) * sqrtf(norm_b));

	/* Keep in range */
	if (similarity > 1)
		similarity = 1.0;
	else if (similarity < -1)
		similarity = -1.0;

	return 1.0f - similarity;
}

float
CosineDistanceSQ8(VectorSQ8 * a, VectorSQ8 * b)
{
	return CosineDistanceSQ8Impl(a->dim, a->data, b->data, a->min, a->diff, b->min, b->diff);
}

VECTOR_TARGET_CLONES static float
CosineDistanceSQ8ToVectorImpl(int dim, uint8 *ax, float *bx, float min_a, float diff_a)
{
	float		scale_a = diff_a / 255.0f;
	float		dot = 0.0;
	float		norm_a = 0.0;
	float		norm_b = 0.0;
	int			i;
	float		similarity;

	for (i = 0; i < dim; i++)
	{
		float		val_a = min_a + (float) ax[i] * scale_a;
		float		val_b = bx[i];

		dot += val_a * val_b;
		norm_a += val_a * val_a;
		norm_b += val_b * val_b;
	}

	similarity = dot / (sqrtf(norm_a) * sqrtf(norm_b));

	/* Keep in range */
	if (similarity > 1)
		similarity = 1.0;
	else if (similarity < -1)
		similarity = -1.0;

	return 1.0f - similarity;
}

float
CosineDistanceSQ8ToVector(VectorSQ8 * a, Vector * b)
{
	return CosineDistanceSQ8ToVectorImpl(a->dim, a->data, b->x, a->min, a->diff);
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
void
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
		float		inv_scale = 255.0f / diff;

		for (i = 0; i < dim; i++)
		{
			/* Quantize to uint8 (0-255) */
			int			q_u8 = (int) ((x[i] - min_val) * inv_scale + 0.5f);

			/* Clamp to [0, 255] */
			if (q_u8 < 0)
				q_u8 = 0;
			else if (q_u8 > 255)
				q_u8 = 255;

			/* Store as signed int8 (subtract 128) */
			out->data[i] = (int8_t) (q_u8 - 128);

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
void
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
		float		inv_scale = 255.0f / diff;

		for (i = 0; i < dim; i++)
		{
			/* Quantize to uint8 (0-255) */
			int			q_u8 = (int) ((x[i] - min_val) * inv_scale + 0.5f);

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
__attribute__((target("avx512f,avx512vnni")))
float
L2SquaredDistanceVNNI(const VectorSQ8_DB * db, const VectorSQ8_Query * query)
{
	__m512i		sum = _mm512_setzero_si512();
	const __m512i *qptr = (const __m512i *) query->data;
	const __m512i *dptr = (const __m512i *) db->data;
	int			dim = db->dim;
	int			physical_dim = PHYSICAL_DIM_FOR(dim);
	int			num_blocks = physical_dim / VNNI_BLOCK_SIZE;
	int			i;

	/*
	 * Process data in 64-byte blocks using AVX-512 VNNI
	 * Each iteration processes one 64-byte block = 64 dimensions
	 * _mm512_dpbusd_epi32(src, unsigned_vec, signed_vec) computes:
	 * dst[i] = src[i] + sum(unsigned[4*i+j] * signed[4*i+j] for j in 0..3)
	 */
	for (i = 0; i < num_blocks; i++)
	{
		__m512i		q = _mm512_load_si512(qptr);
		__m512i		d = _mm512_load_si512(dptr);

		sum = _mm512_dpbusd_epi32(sum, q, d);

		qptr++;
		dptr++;
	}

	/* Reduce 16 x int32 to scalar */
	int32_t		vnni_result = _mm512_reduce_add_epi32(sum);

	/*
	 * Compute true integer dot product:
	 * true_dot = vnni_result + offset_correction
	 *
	 * vnni_result = sum((q_A - 128) * q_B) = sum(q_A * q_B) - 128 * sum(q_B)
	 * offset_correction = 128 * sum(q_B)
	 * Therefore: true_dot = sum(q_A * q_B)
	 */
	int32_t		true_int_dot = vnni_result + query->offset_correction;

	/*
	 * Compute mixed correction term:
	 * mixed = dim * min_A * min_B + min_A * scale_B * sum(q_B) + min_B * scale_A * sum(q_A)
	 */
	float		mixed = (float) dim * db->min_val * query->min_val +
	db->min_val * query->scale * (float) query->sum_q_u8 +
	query->min_val * db->scale * (float) db->sum_q_u8;

	/* Compute real dot product in float */
	float		real_dot = mixed + db->scale * query->scale * (float) true_int_dot;

	/* Final distance: D^2 = term_a + term_b - 2 * (A·B) */
	float		dist_sq = db->term_a + query->term_b - 2.0f * real_dot;

	/* Ensure non-negative (handle numerical errors) */
	return (dist_sq > 0.0f) ? dist_sq : 0.0f;
}
