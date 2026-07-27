#include "../include/algorithms.h"
#include <algorithm>
#include <cmath>

void BruteForce::insert(const VectorItem& v) {
    items.push_back(v);
}

std::vector<std::pair<float,int>> BruteForce::knn(
    const std::vector<float>& q, int k, DistFn dist)
{
    std::vector<std::pair<float,int>> r;
    r.reserve(items.size());
    for (auto& v : items) r.push_back({dist(q, v.emb), v.id});
    if ((int)r.size() > k) {
        std::partial_sort(r.begin(), r.begin() + k, r.end());
        r.resize(k);
    } else {
        std::sort(r.begin(), r.end());
    }
    return r;
}

void BruteForce::remove(int id) {
    items.erase(std::remove_if(items.begin(), items.end(),
        [id](const VectorItem& v){ return v.id == id; }), items.end());
}

KDNode::KDNode(const VectorItem& v) : item(v) {}

KDTree::KDTree(int d) : dims(d) {}

KDTree::~KDTree() { destroy(root); }

KDNode* KDTree::ins(KDNode* n, const VectorItem& v, int d) {
    if (!n) return new KDNode(v);
    int ax = d % dims;
    if (v.emb[ax] < n->item.emb[ax]) n->left  = ins(n->left,  v, d+1);
    else                              n->right = ins(n->right, v, d+1);
    return n;
}

void KDTree::destroy(KDNode* n) {
    if (!n) return;
    destroy(n->left);
    destroy(n->right);
    delete n;
}

void KDTree::knn(KDNode* n, const std::vector<float>& q, int k, int d, DistFn dist,
                 std::priority_queue<std::pair<float,int>>& heap)
{
    if (!n) return;
    float dn = dist(q, n->item.emb);
    if ((int)heap.size() < k || dn < heap.top().first) {
        heap.push({dn, n->item.id});
        if ((int)heap.size() > k) heap.pop();
    }
    int ax = d % dims;
    float diff = q[ax] - n->item.emb[ax];
    KDNode* closer  = diff < 0 ? n->left  : n->right;
    KDNode* farther = diff < 0 ? n->right : n->left;
    knn(closer, q, k, d+1, dist, heap);
    if ((int)heap.size() < k || std::abs(diff) < heap.top().first)
        knn(farther, q, k, d+1, dist, heap);
}

void KDTree::insert(const VectorItem& v) {
    root = ins(root, v, 0);
}

std::vector<std::pair<float,int>> KDTree::knn(const std::vector<float>& q, int k, DistFn dist) {
    std::priority_queue<std::pair<float,int>> heap;
    knn(root, q, k, 0, dist, heap);
    std::vector<std::pair<float,int>> r;
    while (!heap.empty()) { r.push_back(heap.top()); heap.pop(); }
    std::sort(r.begin(), r.end());
    return r;
}

void KDTree::rebuild(const std::vector<VectorItem>& items) {
    destroy(root);
    root = nullptr;
    for (auto& v : items) insert(v);
}

int HNSW::randLevel() {
    std::uniform_real_distribution<float> u(0.0f, 1.0f);
    return (int)std::floor(-std::log(u(rng)) * mL);
}

std::vector<std::pair<float,int>> HNSW::searchLayer(
    const std::vector<float>& q, int ep, int ef, int lyr, DistFn dist)
{
    std::priority_queue<std::pair<float,int>,
        std::vector<std::pair<float,int>>, std::greater<>> cands;
    std::priority_queue<std::pair<float,int>> found;

    if (ep < 0 || !G.count(ep)) return {};
    if ((int)visited.size() <= ep) visited.resize(ep + 1);
    visitToken += 1;

    float d0 = dist(q, G[ep].item.emb);
    visited[ep] = visitToken;
    cands.push({d0, ep});
    found.push({d0, ep});

    while (!cands.empty()) {
        auto [cd, cid] = cands.top(); cands.pop();
        if ((int)found.size() >= ef && cd > found.top().first) break;
        auto& node = G[cid];
        if (lyr >= (int)node.nbrs.size()) continue;
        for (int nid : node.nbrs[lyr]) {
            if (nid < 0) continue;
            if (nid >= (int)visited.size()) visited.resize(nid + 1);
            if (visited[nid] == visitToken) continue;
            auto nit = G.find(nid);
            if (nit == G.end()) continue;
            visited[nid] = visitToken;
            float nd = dist(q, nit->second.item.emb);
            if ((int)found.size() < ef || nd < found.top().first) {
                cands.push({nd, nid});
                found.push({nd, nid});
                if ((int)found.size() > ef) found.pop();
            }
        }
    }

    std::vector<std::pair<float,int>> res;
    while (!found.empty()) { res.push_back(found.top()); found.pop(); }
    std::sort(res.begin(), res.end());
    return res;
}

std::vector<int> HNSW::selectNbrs(std::vector<std::pair<float,int>>& cands, int maxM) {
    std::vector<int> r;
    for (int i = 0; i < std::min((int)cands.size(), maxM); i++)
        r.push_back(cands[i].second);
    return r;
}

HNSW::HNSW(int m, int efBuild)
    : M(m), M0(2*m), ef_build(efBuild), mL(1.0f / std::log((float)m)), rng(42)
{
    G.reserve(256);
    visited.reserve(256);
}

void HNSW::insert(const VectorItem& item, DistFn dist) {
    int id  = item.id;
    int lvl = randLevel();
    G[id]   = {item, lvl, std::vector<std::vector<int>>(lvl + 1)};

    if (entryPt == -1) { entryPt = id; topLayer = lvl; return; }

    int ep = entryPt;
    for (int lc = topLayer; lc > lvl; lc--) {
        if (lc < (int)G[ep].nbrs.size()) {
            auto W = searchLayer(item.emb, ep, 1, lc, dist);
            if (!W.empty()) ep = W[0].second;
        }
    }
    for (int lc = std::min(topLayer, lvl); lc >= 0; lc--) {
        auto W   = searchLayer(item.emb, ep, ef_build, lc, dist);
        int maxM = (lc == 0) ? M0 : M;
        auto sel = selectNbrs(W, maxM);
        G[id].nbrs[lc] = sel;

        for (int nid : sel) {
            if (!G.count(nid)) continue;
            if ((int)G[nid].nbrs.size() <= lc) G[nid].nbrs.resize(lc + 1);
            auto& conn = G[nid].nbrs[lc];
            conn.push_back(id);
            if ((int)conn.size() > maxM) {
                std::vector<std::pair<float,int>> ds;
                for (int c : conn) if (G.count(c))
                    ds.push_back({dist(G[nid].item.emb, G[c].item.emb), c});
                std::sort(ds.begin(), ds.end());
                conn.clear();
                for (int i = 0; i < maxM && i < (int)ds.size(); i++)
                    conn.push_back(ds[i].second);
            }
        }
        if (!W.empty()) ep = W[0].second;
    }
    if (lvl > topLayer) { topLayer = lvl; entryPt = id; }
}

std::vector<std::pair<float,int>> HNSW::knn(
    const std::vector<float>& q, int k, int ef, DistFn dist)
{
    if (entryPt == -1) return {};
    int ep = entryPt;
    for (int lc = topLayer; lc > 0; lc--) {
        if (lc < (int)G[ep].nbrs.size()) {
            auto W = searchLayer(q, ep, 1, lc, dist);
            if (!W.empty()) ep = W[0].second;
        }
    }
    auto W = searchLayer(q, ep, std::max(ef, k), 0, dist);
    if ((int)W.size() > k) W.resize(k);
    return W;
}

void HNSW::remove(int id) {
    if (!G.count(id)) return;
    for (auto& [nid, nd] : G)
        for (auto& layer : nd.nbrs)
            layer.erase(std::remove(layer.begin(), layer.end(), id), layer.end());
    if (entryPt == id) {
        entryPt = -1;
        for (auto& [nid, nd] : G) if (nid != id) { entryPt = nid; break; }
    }
    G.erase(id);
}

HNSW::GraphInfo HNSW::getInfo() {
    GraphInfo gi;
    gi.topLayer  = topLayer;
    gi.nodeCount = (int)G.size();
    int maxL = std::max(topLayer + 1, 1);
    gi.nodesPerLayer.assign(maxL, 0);
    gi.edgesPerLayer.assign(maxL, 0);
    for (auto& [id, nd] : G) {
        gi.nodes.push_back({id, nd.item.metadata, nd.item.category, nd.maxLyr});
        for (int lc = 0; lc <= nd.maxLyr && lc < maxL; lc++) {
            gi.nodesPerLayer[lc]++;
            if (lc < (int)nd.nbrs.size())
                for (int nid : nd.nbrs[lc])
                    if (id < nid) {
                        gi.edgesPerLayer[lc]++;
                        gi.edges.push_back({id, nid, lc});
                    }
        }
    }
    return gi;
}

size_t HNSW::size() const { return G.size(); }

VectorDB::VectorDB(int d) : kdt(d), hnsw(16, 200), dims(d) {}

int VectorDB::insert(const std::string& meta, const std::string& cat,
                     const std::vector<float>& emb, DistFn dist)
{
    std::lock_guard<std::mutex> lk(mu);
    VectorItem v{nextId++, meta, cat, emb};
    store[v.id] = v;
    bf.insert(v);
    kdt.insert(v);
    hnsw.insert(v, dist);
    return v.id;
}

bool VectorDB::remove(int id) {
    std::lock_guard<std::mutex> lk(mu);
    if (!store.count(id)) return false;
    store.erase(id);
    bf.remove(id);
    hnsw.remove(id);
    std::vector<VectorItem> rem;
    for (auto& [i, v] : store) rem.push_back(v);
    kdt.rebuild(rem);
    return true;
}

VectorDB::SearchOut VectorDB::search(const std::vector<float>& q, int k,
                                     const std::string& metric, const std::string& algo)
{
    std::lock_guard<std::mutex> lk(mu);
    auto dfn = getDistFn(metric);
    auto t0  = std::chrono::high_resolution_clock::now();

    std::vector<std::pair<float,int>> raw;
    if      (algo == "bruteforce") raw = bf.knn(q, k, dfn);
    else if (algo == "kdtree")     raw = kdt.knn(q, k, dfn);
    else                           raw = hnsw.knn(q, k, 50, dfn);

    long long us = std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::high_resolution_clock::now() - t0).count();

    SearchOut out; out.us = us; out.algo = algo; out.metric = metric;
    out.hits.reserve(raw.size());
    for (auto& [d, id] : raw) {
        auto it = store.find(id);
        if (it != store.end())
            out.hits.push_back({id, it->second.metadata, it->second.category, it->second.emb, d});
    }
    return out;
}

VectorDB::BenchOut VectorDB::benchmark(const std::vector<float>& q, int k, const std::string& metric) {
    std::lock_guard<std::mutex> lk(mu);
    auto dfn  = getDistFn(metric);
    auto time = [&](auto fn) -> long long {
        auto t = std::chrono::high_resolution_clock::now();
        fn();
        return std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::high_resolution_clock::now() - t).count();
    };
    return {
        time([&]{ bf.knn(q, k, dfn); }),
        time([&]{ kdt.knn(q, k, dfn); }),
        time([&]{ hnsw.knn(q, k, 50, dfn); }),
        (int)store.size()
    };
}

std::vector<VectorItem> VectorDB::all() {
    std::lock_guard<std::mutex> lk(mu);
    std::vector<VectorItem> r;
    r.reserve(store.size());
    for (auto& [id, v] : store) r.push_back(v);
    return r;
}

HNSW::GraphInfo VectorDB::hnswInfo() {
    std::lock_guard<std::mutex> lk(mu);
    return hnsw.getInfo();
}

size_t VectorDB::size() {
    std::lock_guard<std::mutex> lk(mu);
    return store.size();
}
