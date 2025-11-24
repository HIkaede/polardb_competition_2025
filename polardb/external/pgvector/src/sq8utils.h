#ifndef SQ8UTILS_H
#define SQ8UTILS_H

#include "postgres.h"
#include "vector.h"

typedef struct VectorSQ8
{
	int32		vl_len_;		/* varlena header (do not touch directly!) */
	int16		dim;			/* number of dimensions */
	int16		unused;			/* reserved for future use, always zero */
	float		min;
	float		diff;
	uint8		data[FLEXIBLE_ARRAY_MEMBER];
}			VectorSQ8;

#define VECTOR_SQ8_SIZE(_dim)		(offsetof(VectorSQ8, data) + sizeof(uint8)*(_dim))

void QuantizeVector(Vector * v, VectorSQ8 * out);
float L2SquaredDistanceSQ8(VectorSQ8 * a, VectorSQ8 * b);
float L2SquaredDistanceSQ8ToVector(VectorSQ8 * a, Vector * b);
float L2SquaredDistanceSQ8ToVectorExpanded(VectorSQ8 * a, Vector * b, double sum_bx, double sum_bx_sq);
float InnerProductSQ8(VectorSQ8 * a, VectorSQ8 * b);
float InnerProductSQ8ToVector(VectorSQ8 * a, Vector * b);
float CosineDistanceSQ8(VectorSQ8 * a, VectorSQ8 * b);
float CosineDistanceSQ8ToVector(VectorSQ8 * a, Vector * b);

#endif
