#pragma once

#include <string>
#include <vector>

struct VectorItem {
    int id;
    std::string metadata;
    std::string category;
    std::vector<float> emb;
};

using DistFn = float (*)(const std::vector<float>&, const std::vector<float>&);

float euclidean(const std::vector<float>& a, const std::vector<float>& b);
float cosine(const std::vector<float>& a, const std::vector<float>& b);
float manhattan(const std::vector<float>& a, const std::vector<float>& b);
DistFn getDistFn(const std::string& metric);
