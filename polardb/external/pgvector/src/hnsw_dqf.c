#include "postgres.h"

#include <math.h>

#include "common/hashfn.h"
#include "hnsw.h"
#include "hnsw_dqf.h"
#include "utils/hsearch.h"
#include "utils/memutils.h"

#define HNSW_DQF_HOT_CAP 64
#define HNSW_DQF_SEED_CAP 8
#define HNSW_DQF_ZIPF_S 1.07
#define HNSW_DQF_ZIPF_MARGIN 0.85
#define HNSW_DQF_EF_FRACTION 0.6
#define HNSW_DQF_PATIENCE_FRACTION 0.5

typedef struct HnswDqfSeed
{
	ItemPointerData indextid;
	double		distance;
	uint8		level;
} HnswDqfSeed;

typedef struct HnswDqfHotEntry
{
	uint64		signature;
	uint64		frequency;
	uint64		lastSeen;
	double		avgDistance;
	int			seedCount;
	HnswDqfSeed seeds[HNSW_DQF_SEED_CAP];
} HnswDqfHotEntry;

typedef struct HnswDqfFreqEntry
{
	uint64		signature;
	uint64		frequency;
} HnswDqfFreqEntry;

struct HnswDqfState
{
	MemoryContext ctx;
	HTAB		*freqTable;
	uint64		totalQueries;
	int			hotCount;
	HnswDqfHotEntry hot[HNSW_DQF_HOT_CAP];
	double		zipfNorm;
};

typedef struct HnswDqfStateEntry
{
	Oid			key;
	HnswDqfState state;
} HnswDqfStateEntry;

static MemoryContext dqf_memctx = NULL;
static HTAB *dqf_state_htab = NULL;

static uint64 HnswDqfSignature(Datum value, const HnswTypeInfo *typeInfo);
static HnswDqfFreqEntry *HnswDqfTouchFreq(HnswDqfState *state, uint64 signature);
static HnswDqfHotEntry *HnswDqfEnsureHotEntry(HnswDqfState *state, uint64 signature, uint64 frequency);
static HnswDqfHotEntry *HnswDqfFindHotEntry(HnswDqfState *state, uint64 signature);
static bool HnswDqfIsHot(HnswDqfState *state, HnswDqfHotEntry *entry);
static void HnswDqfSortHot(HnswDqfState *state);
static int  HnswDqfHotCmp(const void *a, const void *b);

static void
HnswDqfInitStateStorage(void)
{
	HASHCTL		ctl;

	if (dqf_state_htab != NULL)
		return;

	dqf_memctx = AllocSetContextCreate(TopMemoryContext,
									"HNSW DQF context",
									ALLOCSET_DEFAULT_SIZES);

	MemSet(&ctl, 0, sizeof(ctl));
	ctl.keysize = sizeof(Oid);
	ctl.entrysize = sizeof(HnswDqfStateEntry);
	ctl.hcxt = dqf_memctx;

	dqf_state_htab = hash_create("HNSW DQF states", 8, &ctl,
								HASH_ELEM | HASH_BLOBS | HASH_CONTEXT);
}

static void
HnswDqfInitZipfNorm(HnswDqfState *state)
{
	/* Precompute harmonic constant for the configured hot bucket size */
	state->zipfNorm = 0.0;
	for (int i = 1; i <= HNSW_DQF_HOT_CAP; i++)
		state->zipfNorm += 1.0 / pow(i, HNSW_DQF_ZIPF_S);
}

void
HnswDqfResetPlan(HnswDqfPlan *plan)
{
	MemSet(plan, 0, sizeof(HnswDqfPlan));
}

HnswDqfState *
HnswDqfGetState(Relation index)
{
	HnswDqfStateEntry *entry;
	bool		found;

	HnswDqfInitStateStorage();

	entry = hash_search(dqf_state_htab, &index->rd_id, HASH_ENTER, &found);

	if (!found)
	{
		HnswDqfState *state = &entry->state;

		MemSet(state, 0, sizeof(HnswDqfState));
		state->ctx = AllocSetContextCreate(dqf_memctx,
										"HNSW DQF per-index context",
										ALLOCSET_DEFAULT_SIZES);

		/* Create frequency table */
		HASHCTL		ctl;
		MemSet(&ctl, 0, sizeof(ctl));
		ctl.keysize = sizeof(uint64);
		ctl.entrysize = sizeof(HnswDqfFreqEntry);
		ctl.hcxt = state->ctx;
		state->freqTable = hash_create("HNSW DQF freq table", 128, &ctl,
										HASH_ELEM | HASH_BLOBS | HASH_CONTEXT);

		HnswDqfInitZipfNorm(state);
	}

	return &entry->state;
}

static uint64
HnswDqfSignature(Datum value, const HnswTypeInfo *typeInfo)
{
	(void) typeInfo; /* reserved for future per-type hashing tweaks */

	if (!PointerIsValid(DatumGetPointer(value)))
		return 0;

	return hash_bytes_extended((const unsigned char *) DatumGetPointer(value),
							  VARSIZE_ANY(DatumGetPointer(value)),
							  HNSW_MAGIC_NUMBER);
}

static HnswDqfFreqEntry *
HnswDqfTouchFreq(HnswDqfState *state, uint64 signature)
{
	bool		found;
	HnswDqfFreqEntry *entry;

	entry = hash_search(state->freqTable, &signature, HASH_ENTER, &found);
	if (!found)
		entry->frequency = 0;

	entry->frequency++;
	state->totalQueries++;

	return entry;
}

static int
HnswDqfHotCmp(const void *a, const void *b)
{
	const HnswDqfHotEntry *ea = (const HnswDqfHotEntry *) a;
	const HnswDqfHotEntry *eb = (const HnswDqfHotEntry *) b;

	if (ea->frequency < eb->frequency)
		return 1;
	if (ea->frequency > eb->frequency)
		return -1;
	if (ea->lastSeen < eb->lastSeen)
		return 1;
	if (ea->lastSeen > eb->lastSeen)
		return -1;
	return 0;
}

static void
HnswDqfSortHot(HnswDqfState *state)
{
	if (state->hotCount > 1)
		qsort(state->hot, state->hotCount, sizeof(HnswDqfHotEntry), HnswDqfHotCmp);
}

static HnswDqfHotEntry *
HnswDqfFindHotEntry(HnswDqfState *state, uint64 signature)
{
	for (int i = 0; i < state->hotCount; i++)
	{
		if (state->hot[i].signature == signature)
			return &state->hot[i];
	}

	return NULL;
}

static HnswDqfHotEntry *
HnswDqfEnsureHotEntry(HnswDqfState *state, uint64 signature, uint64 frequency)
{
	HnswDqfHotEntry *entry = HnswDqfFindHotEntry(state, signature);
	bool			 replaced = false;

	if (entry == NULL)
	{
		if (state->hotCount < HNSW_DQF_HOT_CAP)
		{
			entry = &state->hot[state->hotCount++];
			replaced = true;
		}
		else if (frequency > state->hot[state->hotCount - 1].frequency)
		{
			entry = &state->hot[state->hotCount - 1];
			replaced = true;
		}
		else
			return NULL;
	}

	if (replaced)
		MemSet(entry, 0, sizeof(HnswDqfHotEntry));

	entry->signature = signature;
	entry->frequency = frequency;
	entry->lastSeen = state->totalQueries;

	HnswDqfSortHot(state);

	return entry;
}

static bool
HnswDqfIsHot(HnswDqfState *state, HnswDqfHotEntry *entry)
{
	int		rank = 0;

	for (int i = 0; i < state->hotCount; i++)
	{
		if (state->hot[i].signature == entry->signature)
		{
			rank = i + 1; /* 1-based rank */
			break;
		}
	}

	if (rank == 0)
		return false;

	if (state->totalQueries == 0)
		return false;

	/* Expected frequency under Zipf(s) for this rank */
	double expected = ((double) state->totalQueries * (1.0 / pow(rank, HNSW_DQF_ZIPF_S))) / state->zipfNorm;

	return entry->frequency >= expected * HNSW_DQF_ZIPF_MARGIN;
}

static List *
HnswDqfBuildHotSeeds(HnswDqfHotEntry *entry, HnswQuery *q, Relation index, HnswSupport *support, MemoryContext planCtx)
{
	List		*seeds = NIL;
	MemoryContext old = MemoryContextSwitchTo(planCtx);

	for (int i = 0; i < entry->seedCount; i++)
	{
		HnswElement element;
		HnswSearchCandidate *sc;

		if (!ItemPointerIsValid(&entry->seeds[i].indextid))
			continue;

		element = HnswInitElementFromBlock(ItemPointerGetBlockNumber(&entry->seeds[i].indextid),
										 ItemPointerGetOffsetNumber(&entry->seeds[i].indextid));
		element->level = entry->seeds[i].level;

		sc = HnswEntryCandidate(NULL, element, q, index, support, false);
		seeds = lappend(seeds, sc);
	}

	MemoryContextSwitchTo(old);

	return seeds;
}

void
HnswDqfPreparePlan(HnswDqfState *state, Datum value, const HnswTypeInfo *typeInfo, HnswSupport *support,
				  Relation index, HnswQuery *q, HnswElement entryPoint, MemoryContext planCtx, HnswDqfPlan *plan)
{
	HnswDqfFreqEntry *freqEntry;
	HnswDqfHotEntry *hotEntry;

	HnswDqfResetPlan(plan);

	plan->signature = HnswDqfSignature(value, typeInfo);

	freqEntry = HnswDqfTouchFreq(state, plan->signature);
	plan->freq = freqEntry->frequency;
	hotEntry = HnswDqfEnsureHotEntry(state, plan->signature, freqEntry->frequency);

	if (hotEntry && HnswDqfIsHot(state, hotEntry))
	{
		int		defaultEf;
		int		basePatience = HnswGetPatience(index);

		plan->use_hot = true;
		plan->early_stop = true;

		defaultEf = Max(8, (int) ((double) hnsw_ef_search * HNSW_DQF_EF_FRACTION));
		plan->effective_ef = Min(hnsw_ef_search, defaultEf);
		plan->patience_limit = Max(4, (int) ((double) basePatience * HNSW_DQF_PATIENCE_FRACTION));

		plan->hotEntryPoints = HnswDqfBuildHotSeeds(hotEntry, q, index, support, planCtx);

		/* Always include the entry point as a fallback for safety */
		if (entryPoint != NULL)
		{
			MemoryContext old = MemoryContextSwitchTo(planCtx);
			plan->hotEntryPoints = lappend(plan->hotEntryPoints,
										HnswEntryCandidate(NULL, entryPoint, q, index, support, false));
			MemoryContextSwitchTo(old);
		}
	}
}

void
HnswDqfLearn(HnswDqfState *state, const HnswDqfPlan *plan, List *results)
{
	HnswDqfHotEntry *entry;
	int				seedCount = 0;

	if (results == NIL)
		return;

	entry = HnswDqfFindHotEntry(state, plan->signature);
	if (entry == NULL)
		return;

	entry->lastSeen = state->totalQueries;

	for (ListCell *lc = list_head(results); lc != NULL && seedCount < HNSW_DQF_SEED_CAP; lc = lnext(results, lc))
	{
		HnswSearchCandidate *sc = (HnswSearchCandidate *) lfirst(lc);
		HnswElement element = HnswPtrAccess(NULL, sc->element);

		if (element == NULL)
			continue;

		ItemPointerSet(&entry->seeds[seedCount].indextid, element->blkno, element->offno);
		entry->seeds[seedCount].level = element->level;
		entry->seeds[seedCount].distance = sc->distance;
		seedCount++;
	}

	entry->seedCount = seedCount;

	if (seedCount > 0)
	{
		/* Smooth distance to guard against churn */
		double headDistance = entry->seeds[0].distance;
		entry->avgDistance = (entry->avgDistance * 0.5) + (headDistance * 0.5);
	}

	HnswDqfSortHot(state);
}
