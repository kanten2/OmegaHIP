#pragma once
#ifdef INKLING_GRAPH_STEP
struct DecodeStep {
    unsigned token;
    int end;
    int history_count;
    int history_next;
};
#define DYNAMIC_STEP , const DecodeStep *step
#else
#define DYNAMIC_STEP
#endif
