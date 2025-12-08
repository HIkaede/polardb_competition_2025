#include "postgres.h"
#include "sq8utils.h"
#include "halfvec.h"
#include <math.h>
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
	float		diff, scale;
	int			i;
	__m512		min_vec = _mm512_set1_ps(min);
	__m512		max_vec = _mm512_set1_ps(max);
	__m512		temp_vec, scale_vec;
	__m512i		i32_vec;
	__m128i		result_vec;

	for (i = 1; i <= dim - 16; i += 16)
	{
		temp_vec = _mm512_loadu_ps(x + i);

		min_vec = _mm512_min_ps(min_vec, temp_vec);
		max_vec = _mm512_max_ps(max_vec, temp_vec);
	}
	min = _mm512_reduce_min_ps(min_vec);
	max = _mm512_reduce_max_ps(max_vec);

	for (; i < dim; i++)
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
		memset(&out->data[0], 0, dim * sizeof(uint8));
		return;
	}

	scale = 255.0f / diff;
	min = -min * scale;
	min_vec = _mm512_set1_ps(min);
	scale_vec = _mm512_set1_ps(scale);
	for (i = 0; i <= dim - 16; i += 16)
	{
		temp_vec = _mm512_loadu_ps(x + i);
		temp_vec = _mm512_fmadd_ps(temp_vec, scale_vec, min_vec);
		i32_vec = _mm512_cvtps_epi32(temp_vec);
		result_vec = _mm512_cvtusepi32_epi8(i32_vec);
		_mm_storeu_si128((__m128i *) &out->data[i], result_vec);
	}
	for (; i < dim; i++)
		out->data[i] = (uint8) (x[i] * scale + min);
}

VECTOR_TARGET_CLONES static float
L2SquaredDistanceSQ8Impl(int dim, uint8 *ax, uint8 *bx, float min_a, float diff_a, float min_b, float diff_b)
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
