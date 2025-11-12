#ifndef VECTOR_H
#define VECTOR_H

#define VECTOR_MAX_DIM 16000

#define VECTOR_SIZE(_dim)		(offsetof(Vector, x) + sizeof(float)*(_dim))
#define DatumGetVector(x)		((Vector *) PG_DETOAST_DATUM(x))
#define PG_GETARG_VECTOR_P(x)	DatumGetVector(PG_GETARG_DATUM(x))
#define PG_RETURN_VECTOR_P(x)	PG_RETURN_POINTER(x)

typedef struct Vector
{
	int32		vl_len_;		/* varlena header (do not touch directly!) */
	int16		dim;			/* number of dimensions */
	int16		unused;			/* reserved for future use, always zero */
	float		x[FLEXIBLE_ARRAY_MEMBER];
}			Vector;

Vector	   *InitVector(int dim);
void		PrintVector(char *msg, Vector * vector);
int			vector_cmp_internal(Vector * a, Vector * b);

double      vector_l2_distance_direct(const Vector *a, const Vector *b);
double      vector_l2_squared_distance_direct(const Vector *a, const Vector *b);
double      vector_inner_product_direct(const Vector *a, const Vector *b);
double      vector_negative_inner_product_direct(const Vector *a, const Vector *b);
double      vector_cosine_distance_direct(const Vector *a, const Vector *b);
double      vector_l1_distance_direct(const Vector *a, const Vector *b);

/* Low-level SIMD distance computation for operator fusion */
float       vector_l2_squared_distance_raw(int dim, const float *ax, const float *bx);

/* TODO Move to better place */
#if PG_VERSION_NUM >= 160000
#define FUNCTION_PREFIX
#else
#define FUNCTION_PREFIX PGDLLEXPORT
#endif

#endif
