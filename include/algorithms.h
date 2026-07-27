#pragma once

#include "metrics.h"
#include <mutex>
#include <queue>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

class BruteForce {
public:
    std::vector<VectorItem> items;
    void insert(const VectorItem& v);
    std::vector<std::pair<float,int>> knn(const std::vector<float>& q, int k, DistFn dist);
    void remove(int id);
};

struct KDNode {
    VectorItem item;
    KDNode* left  = nullptr;
    KDNode* right = nullptr;
    explicit KDNode(const VectorItem& v);
};

class KDTree {
    KDNode* root = nullptr;
    int dims;
    KDNode* ins(KDNode* n, const VectorItem& v, int d);
    void destroy(KDNode* n);
    void knn(KDNode* n, const std::vector<float>& q, int k, int d, DistFn dist,
             std::priority_queue<std::pair<float,int>>& heap);

public:
    explicit KDTree(int d);
    ~KDTree();
    void insert(const VectorItem& v);
    std::vector<std::pair<float,int>> knn(const std::vector<float>& q, int k, DistFn dist);
    void rebuild(const std::vector<VectorItem>& items);
};

class HNSW {
    struct Node {
        VectorItem item;
        int maxLyr;
        std::vector<std::vector<int>> nbrs;
    };

    std::unordered_map<int, Node> G;
    int M;
    int M0;
    int ef_build;
    float mL;
    int topLayer = -1;
    int entryPt  = -1;
    std::mt19937 rng;
    std::vector<int> visited;
    int visitToken = 1;

    int randLevel();
    std::vector<std::pair<float,int>> searchLayer(const std::vector<float>& q, int ep,
        int ef, int lyr, DistFn dist);
    std::vector<int> selectNbrs(std::vector<std::pair<float,int>>& cands, int maxM);

public:
    HNSW(int m = 16, int efBuild = 200);
    void insert(const VectorItem& item, DistFn dist);
    std::vector<std::pair<float,int>> knn(const std::vector<float>& q, int k, int ef, DistFn dist);
    void remove(int id);

    struct GraphInfo {
        int topLayer;
        int nodeCount;
        std::vector<int> nodesPerLayer;
        std::vector<int> edgesPerLayer;
        struct NV { int id; std::string metadata; std::string category; int maxLyr; };
        struct EV { int src; int dst; int lyr; };
        std::vector<NV> nodes;
        std::vector<EV> edges;
    };

    GraphInfo getInfo();
    size_t size() const;
};

class VectorDB {
    std::unordered_map<int, VectorItem> store;
    BruteForce bf;
    KDTree     kdt;
    HNSW       hnsw;
    std::mutex mu;
    int nextId = 1;

public:
    const int dims;
    explicit VectorDB(int d);

    int insert(const std::string& meta, const std::string& cat,
               const std::vector<float>& emb, DistFn dist);
    bool remove(int id);

    struct Hit {
        int id;
        std::string meta;
        std::string cat;
        std::vector<float> emb;
        float dist;
    };

    struct SearchOut {
        std::vector<Hit> hits;
        long long us;
        std::string algo;
        std::string metric;
    };

    SearchOut search(const std::vector<float>& q, int k,
                     const std::string& metric, const std::string& algo);

    struct BenchOut {
        long long bfUs;
        long long kdUs;
        long long hnswUs;
        int n;
    };

    BenchOut benchmark(const std::vector<float>& q, int k, const std::string& metric);
    std::vector<VectorItem> all();
    HNSW::GraphInfo hnswInfo();
    size_t size();
};
