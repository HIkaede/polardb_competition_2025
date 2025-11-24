#include "postgres.h"
#include "sq8utils.h"
#include <math.h>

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
		for (i = 0; i < dim; i++)
			out->data[i] = (uint8) ((x[i] - min) / diff * 255.0);
	}
}

float
L2SquaredDistanceSQ8(VectorSQ8 * a, VectorSQ8 * b)
{
	int			dim = a->dim;
	uint8	   *ax = a->data;
	uint8	   *bx = b->data;
	float		min_a = a->min;
	float		diff_a = a->diff;
	float		min_b = b->min;
	float		diff_b = b->diff;
	float		sum = 0.0;
	int			i;

	for (i = 0; i < dim; i++)
	{
		float		val_a = min_a + (float) ax[i] / 255.0 * diff_a;
		float		val_b = min_b + (float) bx[i] / 255.0 * diff_b;
		float		diff = val_a - val_b;

		sum += diff * diff;
	}

	return sum;
}

float
L2SquaredDistanceSQ8ToVector(VectorSQ8 * a, Vector * b)
{
	int			dim = a->dim;
	uint8	   *ax = a->data;
	float	   *bx = b->x;
	float		min_a = a->min;
	float		diff_a = a->diff;
	float		sum = 0.0;
	int			i;

	for (i = 0; i < dim; i++)
	{
		float		val_a = min_a + (float) ax[i] / 255.0 * diff_a;
		float		diff = val_a - bx[i];

		sum += diff * diff;
	}

	return sum;
}
