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

static inline float
_mm256_hmin_ps(__m256 a)
{
	__m256 b;
	__m128 low, high, tmp;

	b = _mm256_permute2f128_ps(a, a, 1);
	a = _mm256_min_ps(a, b);

	low = _mm256_extractf128_ps(a, 0);
	high = _mm256_extractf128_ps(a, 1);
	tmp = _mm_min_ps(low, high);

	tmp = _mm_min_ps(tmp, _mm_shuffle_ps(tmp, tmp, _MM_SHUFFLE(1, 0, 3, 2)));
	tmp = _mm_min_ps(tmp, _mm_shuffle_ps(tmp, tmp, _MM_SHUFFLE(2, 3, 0, 1)));
	return _mm_cvtss_f32(tmp);
}

static inline float
_mm256_hmax_ps(__m256 a)
{
	__m256 b;
	__m128 low, high, tmp;

	b = _mm256_permute2f128_ps(a, a, 1);
	a = _mm256_max_ps(a, b);

	low = _mm256_extractf128_ps(a, 0);
	high = _mm256_extractf128_ps(a, 1);
	tmp = _mm_max_ps(low, high);

	tmp = _mm_max_ps(tmp, _mm_shuffle_ps(tmp, tmp, _MM_SHUFFLE(1, 0, 3, 2)));
	tmp = _mm_max_ps(tmp, _mm_shuffle_ps(tmp, tmp, _MM_SHUFFLE(0, 0, 2, 2)));
	return _mm_cvtss_f32(tmp);
}

void
QuantizeVector(Vector *v, VectorSQ8 *out)
{
	int dim = v->dim;
	float *x = v->x;
	float min = x[0];
	float max = x[0];
	float diff;
	int i;
	__m256 min_vec = _mm256_set1_ps(min);
	__m256 max_vec = _mm256_set1_ps(max);
	__m256 vec;
	__mmask8 mask;
	__m128 low, high;

	for (i = 0; i <= dim - 8; i += 8)
	{
		vec = _mm256_loadu_ps(&x[i]);
		min_vec = _mm256_min_ps(min_vec, vec);
		max_vec = _mm256_max_ps(max_vec, vec);
	}
	min = _mm256_hmin_ps(min_vec);
	max = _mm256_hmax_ps(max_vec);

	for (; i < dim; i++)
	{
		min = fminf(min, x[i]);
		max = fmaxf(max, x[i]);
	}

	diff = max - min;
	out->dim = dim;
	out->unused = 1;
	out->min = min;
	out->diff = diff;
	SET_VARSIZE(out, VECTOR_SQ8_SIZE(dim));

	if (diff == 0)
	{
		memset(out->data, 0, dim * sizeof(uint8));
	}
	else
	{
		float inv_diff = 1.0f / diff;

		for (i = 0; i < dim; i++)
			out->data[i] = (uint8)((x[i] - min) * inv_diff * 255.0f);
	}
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
