#include "yaml_reader.h"

#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

using bc::serving::parse_yaml;
using Json = nlohmann::json;

static void expect(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "yaml_reader_test: %s\n", what);
        std::exit(1);
    }
}
static bool refuses(const std::string& text, const char* fragment) {
    try {
        parse_yaml(text, "t.yaml");
    } catch (const std::runtime_error& e) {
        return std::string(e.what()).find(fragment) != std::string::npos;
    }
    return false;
}

int main() {
    const Json j = parse_yaml(
        "# comment\nschema: 1\nname: gfx1100\nquoted: \"7\"\nflag: true\noff: false\nnone: ~\nratio: 0.5\n"
        "neg: -125\nlist: [a, 2, \"3\"]\nnested:\n  key: {x: 1, y: [ ]}\n",
        "t.yaml");
    expect(j.at("schema") == 1 && j.at("name") == "gfx1100", "plain scalars");
    expect(j.at("quoted") == "7" && j.at("quoted").is_string(), "a quoted scalar is a string");
    expect(j.at("flag") == true && j.at("off") == false && j.at("none").is_null(), "booleans and null");
    expect(j.at("ratio") == 0.5 && j.at("neg") == -125, "numbers");
    expect(j.at("list") == Json::array({"a", 2, "3"}), "sequences");
    expect(j.at("nested").at("key").at("x") == 1 && j.at("nested").at("key").at("y").empty(), "nesting");
    expect(parse_yaml("", "t.yaml").is_null() && parse_yaml("# only a comment\n", "t.yaml").is_null(),
           "an empty document is null");
    expect(refuses("a: 1\na: 2\n", "duplicate key 'a'"), "duplicate keys are refused");
    expect(refuses("a: &x 1\nb: *x\n", "anchors"), "anchors are refused");
    expect(refuses("a: [1, 2\n", "t.yaml"), "a parse error names the file");
    try {
        parse_yaml("a: 1\na: 2\n", "t.yaml");
        expect(false, "duplicate keys");
    } catch (const std::runtime_error& e) {
        expect(std::string(e.what()) == "t.yaml: duplicate key 'a'", "the file name is said once");
    }
    try {
        parse_yaml("a: [1, 2\nb: 3\n", "t.yaml");
        expect(false, "parse error");
    } catch (const std::runtime_error& e) {
        // The parser finds the unterminated flow sequence while reading line 2 (rapidyaml's lines start at 1).
        expect(std::string(e.what()).find("t.yaml: line 2:") == 0, "a parse error names its 1-based line");
    }
    expect(refuses("schema: 1\n---\nname: x\n", "one document"), "two documents are refused");
    expect(refuses("flag: !!str true\n", "tags"), "tags are refused");
    expect(parse_yaml("n: 0x1.8p1\n", "t.yaml").at("n") == "0x1.8p1", "a hexadecimal float stays a string");
    expect(parse_yaml("n: 1e3\nm: -2.5\n", "t.yaml").at("m") == -2.5, "decimal floats stay numbers");
    return 0;
}
