#include "../include/common.h"

#include <algorithm>
#include <iomanip>

std::string jS(const std::string& s) {
    std::string o = "\"";
    for (char c : s) {
        if (c == '"')  o += "\\\"";
        else if (c == '\\') o += "\\\\";
        else if (c == '\n') o += "\\n";
        else if (c == '\r') o += "\\r";
        else if (c == '\t') o += "\\t";
        else o += c;
    }
    o += '"';
    return o;
}

std::string jVec(const std::vector<float>& v) {
    std::ostringstream ss;
    jVecStream(ss, v);
    return ss.str();
}

std::vector<float> parseVec(const std::string& s) {
    std::vector<float> v;
    std::istringstream ss(s);
    std::string token;
    while (std::getline(ss, token, ',')) {
        try { v.push_back(std::stof(token)); } catch (...) {}
    }
    return v;
}

std::string extractStr(const std::string& body, const std::string& key) {
    size_t p = body.find('"' + key + '"');
    if (p == std::string::npos) return "";
    p = body.find(':', p);
    if (p == std::string::npos) return "";
    p++;
    while (p < body.size() && std::isspace(static_cast<unsigned char>(body[p]))) p++;
    if (p >= body.size() || body[p] != '"') return "";
    p++;
    std::string result;
    while (p < body.size()) {
        if (body[p] == '"') break;
        if (body[p] == '\\' && p + 1 < body.size()) {
            p++;
            switch (body[p]) {
                case '"': result += '"'; break;
                case '\\': result += '\\'; break;
                case 'n': result += '\n'; break;
                case 'r': result += '\r'; break;
                case 't': result += '\t'; break;
                default: result += body[p]; break;
            }
        } else {
            result += body[p];
        }
        p++;
    }
    return result;
}

int extractInt(const std::string& body, const std::string& key, int def) {
    size_t p = body.find('"' + key + '"');
    if (p == std::string::npos) return def;
    p = body.find(':', p);
    if (p == std::string::npos) return def;
    p++;
    while (p < body.size() && std::isspace(static_cast<unsigned char>(body[p]))) p++;
    try { return std::stoi(body.substr(p)); } catch (...) { return def; }
}

bool parseBody(const std::string& b, std::string& meta, std::string& cat, std::vector<float>& emb) {
    meta = extractStr(b, "metadata");
    cat  = extractStr(b, "category");
    emb.clear();
    size_t p = b.find('"' + std::string("embedding") + '"');
    if (p == std::string::npos) return false;
    p = b.find('[', p);
    if (p == std::string::npos) return false;
    size_t e = b.find(']', p);
    if (e == std::string::npos) return false;
    emb = parseVec(b.substr(p + 1, e - p - 1));
    return !meta.empty() && !emb.empty();
}

void cors(httplib::Response& res) {
    res.set_header("Access-Control-Allow-Origin",  "*");
    res.set_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS");
    res.set_header("Access-Control-Allow-Headers", "Content-Type");
}

std::vector<std::string> chunkText(const std::string& text, int chunkWords, int overlapWords) {
    std::istringstream ss(text);
    std::vector<std::string> words;
    std::string w;
    while (ss >> w) words.push_back(w);
    if (words.empty()) return {};
    if ((int)words.size() <= chunkWords) return {text};
    std::vector<std::string> chunks;
    int step = chunkWords - overlapWords;
    for (int i = 0; i < (int)words.size(); i += step) {
        int end = std::min(i + chunkWords, (int)words.size());
        std::string chunk;
        for (int j = i; j < end; j++) {
            if (j > i) chunk += ' ';
            chunk += words[j];
        }
        chunks.push_back(chunk);
        if (end == (int)words.size()) break;
    }
    return chunks;
}
