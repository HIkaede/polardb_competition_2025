#include "postgres.h"
#include "sq8utils.h"
#include "halfvec.h"
#include <math.h>

#if defined(__x86_64__)
#include <immintrin.h>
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

static float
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

static float
L2SquaredDistanceSQ8ToVector_Default(int dim, uint8 *ax, float *bx, float min_a, float diff_a)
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

#if defined(__x86_64__)
__attribute__((target("avx2")))
static float
L2SquaredDistanceSQ8ToVector_AVX2(int dim, uint8 *ax, float *bx, float min_a, float diff_a)
{
	float		sum = 0.0;
	float		scale_a = diff_a / 255.0f;
	int			i = 0;

	if (dim >= 8)
	{
		__m256		v_sum = _mm256_setzero_ps();
		__m256		v_min = _mm256_set1_ps(min_a);
		__m256		v_scale = _mm256_set1_ps(scale_a);
		__m128		v_sum_low;
		__m128		v_sum_high;

		for (; i + 7 < dim; i += 8)
		{
			__m128i		v_u8;
			__m256i		v_i32;
			__m256		v_vals;
			__m256		v_b;
			__m256		v_diff;

			v_u8 = _mm_loadu_si64((__m128i *) &ax[i]);
			v_i32 = _mm256_cvtepu8_epi32(v_u8);
			v_vals = _mm256_cvtepi32_ps(v_i32);
			v_vals = _mm256_fmadd_ps(v_vals, v_scale, v_min);
			v_b = _mm256_loadu_ps(&bx[i]);
			v_diff = _mm256_sub_ps(v_vals, v_b);
			v_sum = _mm256_fmadd_ps(v_diff, v_diff, v_sum);
		}

		v_sum_low = _mm256_castps256_ps128(v_sum);
		v_sum_high = _mm256_extractf128_ps(v_sum, 1);
		v_sum_low = _mm_add_ps(v_sum_low, v_sum_high);
		v_sum_low = _mm_hadd_ps(v_sum_low, v_sum_low);
		v_sum_low = _mm_hadd_ps(v_sum_low, v_sum_low);
		sum += _mm_cvtss_f32(v_sum_low);
	}

	for (; i < dim; i++)
	{
		float		val_a = min_a + (float) ax[i] * scale_a;
		float		diff = val_a - bx[i];

		sum += diff * diff;
	}

	return sum;
}

__attribute__((target("avx512f,avx512bw")))
static float
L2SquaredDistanceSQ8ToVector_AVX512(int dim, uint8 *ax, float *bx, float min_a, float diff_a)
{
	float		sum = 0.0;
	float		scale_a = diff_a / 255.0f;
	int			i = 0;

	if (dim >= 16)
	{
		__m512		v_sum = _mm512_setzero_ps();
		__m512		v_min = _mm512_set1_ps(min_a);
		__m512		v_scale = _mm512_set1_ps(scale_a);

		for (; i + 15 < dim; i += 16)
		{
			__m128i		v_u8;
			__m512i		v_i32;
			__m512		v_vals;
			__m512		v_b;
			__m512		v_diff;

			v_u8 = _mm_loadu_si128((__m128i *) &ax[i]);
			v_i32 = _mm512_cvtepu8_epi32(v_u8);
			v_vals = _mm512_cvtepi32_ps(v_i32);
			v_vals = _mm512_fmadd_ps(v_vals, v_scale, v_min);
			v_b = _mm512_loadu_ps(&bx[i]);
			v_diff = _mm512_sub_ps(v_vals, v_b);
			v_sum = _mm512_fmadd_ps(v_diff, v_diff, v_sum);
		}

		sum += _mm512_reduce_add_ps(v_sum);
	}

	for (; i < dim; i++)
	{
		float		val_a = min_a + (float) ax[i] * scale_a;
		float		diff = val_a - bx[i];

		sum += diff * diff;
	}

	return sum;
}
#endif

float
L2SquaredDistanceSQ8ToVector(VectorSQ8 * a, Vector * b)
{
#if defined(__x86_64__)
	if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw"))
		return L2SquaredDistanceSQ8ToVector_AVX512(a->dim, a->data, b->x, a->min, a->diff);
	if (__builtin_cpu_supports("avx2"))
		return L2SquaredDistanceSQ8ToVector_AVX2(a->dim, a->data, b->x, a->min, a->diff);
#endif
	return L2SquaredDistanceSQ8ToVector_Default(a->dim, a->data, b->x, a->min, a->diff);
}

static float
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

static float
InnerProductSQ8ToVector_Default(int dim, uint8 *ax, float *bx, float min_a, float diff_a)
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

#if defined(__x86_64__)
__attribute__((target("avx2")))
static float
InnerProductSQ8ToVector_AVX2(int dim, uint8 *ax, float *bx, float min_a, float diff_a)
{
	float		sum = 0.0;
	float		scale_a = diff_a / 255.0f;
	int			i = 0;

	if (dim >= 8)
	{
		__m256		v_sum = _mm256_setzero_ps();
		__m256		v_min = _mm256_set1_ps(min_a);
		__m256		v_scale = _mm256_set1_ps(scale_a);
		__m128		v_sum_low;
		__m128		v_sum_high;

		for (; i + 7 < dim; i += 8)
		{
			__m128i		v_u8;
			__m256i		v_i32;
			__m256		v_vals;
			__m256		v_b;

			v_u8 = _mm_loadu_si64((__m128i *) &ax[i]);
			v_i32 = _mm256_cvtepu8_epi32(v_u8);
			v_vals = _mm256_cvtepi32_ps(v_i32);
			v_vals = _mm256_fmadd_ps(v_vals, v_scale, v_min);
			v_b = _mm256_loadu_ps(&bx[i]);
			v_sum = _mm256_fmadd_ps(v_vals, v_b, v_sum);
		}

		v_sum_low = _mm256_castps256_ps128(v_sum);
		v_sum_high = _mm256_extractf128_ps(v_sum, 1);
		v_sum_low = _mm_add_ps(v_sum_low, v_sum_high);
		v_sum_low = _mm_hadd_ps(v_sum_low, v_sum_low);
		v_sum_low = _mm_hadd_ps(v_sum_low, v_sum_low);
		sum += _mm_cvtss_f32(v_sum_low);
	}

	for (; i < dim; i++)
	{
		float		val_a = min_a + (float) ax[i] * scale_a;
		sum += val_a * bx[i];
	}

	return sum;
}

__attribute__((target("avx512f,avx512bw")))
static float
InnerProductSQ8ToVector_AVX512(int dim, uint8 *ax, float *bx, float min_a, float diff_a)
{
	float		sum = 0.0;
	float		scale_a = diff_a / 255.0f;
	int			i = 0;

	if (dim >= 16)
	{
		__m512		v_sum = _mm512_setzero_ps();
		__m512		v_min = _mm512_set1_ps(min_a);
		__m512		v_scale = _mm512_set1_ps(scale_a);

		for (; i + 15 < dim; i += 16)
		{
			__m128i		v_u8;
			__m512i		v_i32;
			__m512		v_vals;
			__m512		v_b;

			v_u8 = _mm_loadu_si128((__m128i *) &ax[i]);
			v_i32 = _mm512_cvtepu8_epi32(v_u8);
			v_vals = _mm512_cvtepi32_ps(v_i32);
			v_vals = _mm512_fmadd_ps(v_vals, v_scale, v_min);
			v_b = _mm512_loadu_ps(&bx[i]);
			v_sum = _mm512_fmadd_ps(v_vals, v_b, v_sum);
		}

		sum += _mm512_reduce_add_ps(v_sum);
	}

	for (; i < dim; i++)
	{
		float		val_a = min_a + (float) ax[i] * scale_a;
		sum += val_a * bx[i];
	}

	return sum;
}
#endif

float
InnerProductSQ8ToVector(VectorSQ8 * a, Vector * b)
{
#if defined(__x86_64__)
	if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw"))
		return InnerProductSQ8ToVector_AVX512(a->dim, a->data, b->x, a->min, a->diff);
	if (__builtin_cpu_supports("avx2"))
		return InnerProductSQ8ToVector_AVX2(a->dim, a->data, b->x, a->min, a->diff);
#endif
	return InnerProductSQ8ToVector_Default(a->dim, a->data, b->x, a->min, a->diff);
}

static float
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

static float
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
