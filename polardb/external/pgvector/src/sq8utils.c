#include "postgres.h"
#include "sq8utils.h"
#include "halfvec.h"
#include <math.h>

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
		if (x[i] < min)
			min = x[i];
		if (x[i] > max)
			max = x[i];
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
