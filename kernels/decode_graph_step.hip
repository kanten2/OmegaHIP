#define INKLING_GRAPH_STEP
#include "decode_adjacent_kv.hip"
#include "decode_layer_conv.hip"
#include "qk_batch.hip"
#include "attention_score_bias.hip"
#include "attention_softmax.hip"
#include "value_batch.hip"
#include "bias_softmax_value.hip"
