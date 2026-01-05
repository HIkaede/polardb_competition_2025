#ifndef SQ8UTILS_H
#define SQ8UTILS_H

#include "postgres.h"
#include "vector.h"
#include "halfvec.h"
#include <stdint.h>

typedef struct VectorSQ8
{
	int32		vl_len_;		/* varlena header (do not touch directly!) */
	int16		dim;			/* number of dimensions */
	int16		unused;			/* reserved for future use, always zero */
	float		min;			/* min value in original vector */
	float		scale;			/* (max - min) / 255 */
	float		term_a;			/* precomputed ||A||^2 for distance calculation */
	int32		sum_q_u8;		/* sum of uint8 quantized values (0-255) */
	uint8		data[FLEXIBLE_ARRAY_MEMBER];
}			VectorSQ8;

#define VECTOR_SQ8_SIZE(_dim)		(offsetof(VectorSQ8, data) + sizeof(uint8)*(_dim))

/* AVX-512 VNNI optimized structures for variable dimensions */
#define VNNI_BLOCK_SIZE 64      /* AVX-512 register processes 64 bytes at a time */
#define MIN_DIM_FOR_VNNI 64     /* Minimum dimension to use VNNI optimization */
#define MAX_PHYSICAL_DIM 256    /* Maximum supported physical dimension */
#define ALIGN_64 __attribute__((aligned(64)))

/* Calculate physical dimension (rounded up to VNNI_BLOCK_SIZE) */
#define PHYSICAL_DIM_FOR(logical_dim) \
	(((logical_dim) + VNNI_BLOCK_SIZE - 1) / VNNI_BLOCK_SIZE * VNNI_BLOCK_SIZE)

/* Database Vector - stored with signed int8 (offset by -128) */
typedef struct VectorSQ8_DB
{
	int32		vl_len_;		/* varlena header */
	int16		dim;			/* logical dimensions */
	int16		unused;
	float		min_val;		/* min value in original vector */
	float		scale;			/* (max - min) / 255 */
	float		term_a;			/* precomputed ||A||^2 for distance calculation */
	int32_t		sum_q_u8;		/* sum of original uint8 quantized values (0-255) */
	ALIGN_64	int8_t	data[MAX_PHYSICAL_DIM];  /* signed int8 data with padding zeros */
}			VectorSQ8_DB;

#define VECTOR_SQ8_DB_SIZE(logical_dim)		(offsetof(VectorSQ8_DB, data) + PHYSICAL_DIM_FOR(logical_dim))

/* Query Vector - prepared at runtime with unsigned uint8 */
typedef struct VectorSQ8_Query
{
	int16		dim;			/* logical dimensions */
	int16		unused;
	float		min_val;
	float		scale;
	float		term_b;			/* computed ||B||^2 */
	int32_t		sum_q_u8;		/* sum of uint8 values */
	int32_t		offset_correction;  /* 128 * sum_q_u8 for VNNI correction */
	uint8_t*	data;  /* unsigned uint8 data with padding zeros */
}			VectorSQ8_Query;

/* Original functions */
void QuantizeVector(Vector * v, VectorSQ8 * out);
float L2SquaredDistanceSQ8(VectorSQ8 * a, VectorSQ8 * b);
float L2SquaredDistanceSQ8ToVector(VectorSQ8 * a, Vector * b);
float InnerProductSQ8(VectorSQ8 * a, VectorSQ8 * b);
float InnerProductSQ8ToVector(VectorSQ8 * a, Vector * b);
float CosineDistanceSQ8(VectorSQ8 * a, VectorSQ8 * b);
float CosineDistanceSQ8ToVector(VectorSQ8 * a, Vector * b);

/* AVX-512 VNNI optimized functions for variable dimensions (>= 64) */
void QuantizeVectorDB(Vector * v, VectorSQ8_DB * out);
void PrepareQueryVector(Vector * v, VectorSQ8_Query * out);
float L2SquaredDistanceVNNI(const VectorSQ8 * db, int dim, float min_val, float scale, int32_t sum_q_u8, float term_b, int32_t offset_correction, const uint8_t * data);

/* HalfVector quantization functions */
void QuantizeHalfVector(HalfVector * v, VectorSQ8 * out);
float L2SquaredDistanceSQ8ToHalfVector(VectorSQ8 * a, HalfVector * b);
float InnerProductSQ8ToHalfVector(VectorSQ8 * a, HalfVector * b);
float CosineDistanceSQ8ToHalfVector(VectorSQ8 * a, HalfVector * b);

#endif
