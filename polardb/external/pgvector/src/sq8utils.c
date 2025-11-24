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
QuantizeVector(Vector *v, VectorSQ8 *out)
{
	int dim = v->dim;
	float *x = v->x;
	float min = x[0];
	float max = x[0];
	float diff;
	int i;

	for (i = 0; i < dim; i++)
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
L2SquaredDistanceSQ8ToVectorExpandedImpl(int dim, uint8 *ax, float *bx, float min_a, float diff_a, double sum_bx, double sum_bx_sq)
{
	long long	sum_ax = 0;
	long long	sum_ax_sq = 0;
	double		sum_ax_bx = 0.0;
	int			i;

	for (i = 0; i < dim; i++)
	{
		sum_ax += ax[i];
		sum_ax_sq += (int) ax[i] * (int) ax[i];
		sum_ax_bx += (double) ax[i] * (double) bx[i];
	}

	double		scale_a = diff_a / 255.0f;
	double		term1 = (double) dim * min_a * min_a - 2 * min_a * sum_bx + sum_bx_sq;
	double		term2 = 2 * scale_a * min_a * sum_ax - 2 * scale_a * sum_ax_bx;
	double		term3 = scale_a * scale_a * sum_ax_sq;

	return (float) (term1 + term2 + term3);
}

float
L2SquaredDistanceSQ8ToVectorExpanded(VectorSQ8 * a, Vector * b, double sum_bx, double sum_bx_sq)
{
	return L2SquaredDistanceSQ8ToVectorExpandedImpl(a->dim, a->data, b->x, a->min, a->diff, sum_bx, sum_bx_sq);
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
