#pragma once
#include <vector>
namespace stan { namespace model {
struct model_base { unsigned calls = 0; bool missing_trace = false; };
} }
