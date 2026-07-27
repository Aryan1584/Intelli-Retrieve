#include "../include/ollama.h"
#include "../include/common.h"
#include <httplib.h>
#include <cmath>
#include <sstream>

OllamaClient::OllamaClient(const std::string& host_, int port_)
    : host(host_), port(port_), embedModel("nomic-embed-text"), genModel("llama3.2") {}

std::string OllamaClient::escapeJson(const std::string& s) {
    std::string o;
    for (char c : s) {
        if (c == '"')  o += "\\\"";
        else if (c == '\\') o += "\\\\";
        else if (c == '\n') o += "\\n";
        else if (c == '\r') o += "\\r";
        else if (c == '\t') o += "\\t";
        else o += c;
    }
    return o;
}

bool OllamaClient::isAvailable() {
    httplib::Client cli(host.c_str(), port);
    cli.set_connection_timeout(2, 0);
    auto res = cli.Get("/api/tags");
    return res && res->status == 200;
}

std::vector<float> OllamaClient::embed(const std::string& text) {
    httplib::Client cli(host.c_str(), port);
    cli.set_connection_timeout(3, 0);
    cli.set_read_timeout(30, 0);
    std::string body = "{\"model\":\"" + escapeJson(embedModel) + "\",\"prompt\":\"" + escapeJson(text) + "\"}";
    auto res = cli.Post("/api/embeddings", body, "application/json");
    if (!res || res->status != 200) return {};
    return parseVec(res->body.substr(res->body.find('[') + 1, res->body.find(']') - res->body.find('[') - 1));
}

std::string OllamaClient::generate(const std::string& prompt) {
    httplib::Client cli(host.c_str(), port);
    cli.set_connection_timeout(3, 0);
    cli.set_read_timeout(180, 0);
    std::string body = "{\"model\":\"" + escapeJson(genModel) + "\",\"prompt\":\"" + escapeJson(prompt) + "\",\"stream\":false}";
    auto res = cli.Post("/api/generate", body, "application/json");
    if (!res || res->status != 200) return "ERROR: Ollama unavailable. Run: ollama serve";
    return extractStr(res->body, "response");
}
