#pragma once

#include <string>
#include <vector>

class OllamaClient {
    std::string host;
    int port;

    static std::string escapeJson(const std::string& s);

public:
    std::string embedModel;
    std::string genModel;

    OllamaClient(const std::string& host = "127.0.0.1", int port = 11434);
    bool isAvailable();
    std::vector<float> embed(const std::string& text);
    std::string generate(const std::string& prompt);
};
