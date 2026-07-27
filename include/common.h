#pragma once

#include "httplib.h"
#include <sstream>
#include <string>
#include <vector>

static constexpr int DIMS = 16;

std::string jS(const std::string& s);
std::string jVec(const std::vector<float>& v);
inline void jVecStream(std::ostringstream& ss, const std::vector<float>& v) {
    ss << '[';
    for (size_t i = 0; i < v.size(); i++) {
        if (i) ss << ',';
        ss << std::fixed << std::setprecision(4) << v[i];
    }
    ss << ']';
}
std::vector<float> parseVec(const std::string& s);
std::string extractStr(const std::string& body, const std::string& key);
int extractInt(const std::string& body, const std::string& key, int def = 0);
bool parseBody(const std::string& b, std::string& meta, std::string& cat, std::vector<float>& emb);
void cors(httplib::Response& res);
std::vector<std::string> chunkText(const std::string& text, int chunkWords = 250, int overlapWords = 30);
