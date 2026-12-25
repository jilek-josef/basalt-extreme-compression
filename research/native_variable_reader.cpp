#ifndef FIXED_STREAM_ENTRY
#define FIXED_STREAM_ENTRY fixed_stream_full_main
#endif
#ifndef VARIABLE_READER_ENTRY
#define VARIABLE_READER_ENTRY main
#endif
#include "native_fixed_stream.cpp"

namespace {

struct BlockResult {
    size_t workspace_bytes = 0;
};

void write_u32(std::ofstream& output, uint32_t value) {
    output.write(reinterpret_cast<const char*>(&value), 4);
}

void write_u64(std::ofstream& output, uint64_t value) {
    output.write(reinterpret_cast<const char*>(&value), 8);
}

void write_converted(const std::string& path, int rows, int cols,
                     const std::vector<uint8_t>& data,
                     const std::vector<uint16_t>& selection,
                     const std::vector<size_t>& offsets,
                     const std::vector<uint8_t>& raw_scales, int first_rate) {
    std::ofstream output(path, std::ios::binary);
    if (!output) throw std::runtime_error("cannot create converted container");
    output.write("VPAIR001", 8);
    write_u32(output, rows);
    write_u32(output, cols);
    write_u32(output, uint32_t(selection.size()));
    write_u32(output, 5);
    const uint8_t alphabet[8] = {uint8_t(first_rate), uint8_t(first_rate + 2), uint8_t(first_rate + 4),
                                 uint8_t(first_rate + 6), uint8_t(first_rate + 8), 0, 0, 0};
    output.write(reinterpret_cast<const char*>(alphabet), 8);
    for (uint16_t option : selection) {
        if (option > 4) throw std::runtime_error("invalid rate option during conversion");
        const uint8_t value = uint8_t(option);
        output.write(reinterpret_cast<const char*>(&value), 1);
    }
    const int output_tiles = rows / 16, input_tiles = cols / 16;
    for (uint16_t option = 0; option < 5; ++option) {
        const int rate = first_rate + 2 * option;
        uint64_t payload_bytes = 0;
        for (size_t tile = 0; tile < selection.size(); ++tile)
            if (selection[tile] == option) payload_bytes += 4 + 2 * rate;
        write_u64(output, payload_bytes);
        for (int pair = 0; pair < output_tiles / 2; ++pair) {
            for (int kt = 0; kt < input_tiles; ++kt) {
                for (int phase = 0; phase < 2; ++phase) {
                    const int ot = 2 * pair + phase;
                    const size_t tile = size_t(ot) * input_tiles + kt;
                    if (selection[tile] != option) continue;
                    write_u32(output, uint32_t(tile));
                    output.write(reinterpret_cast<const char*>(data.data() + offsets[tile]), 2 * rate);
                }
            }
        }
    }
    output.write(reinterpret_cast<const char*>(raw_scales.data()), raw_scales.size());
    if (!output) throw std::runtime_error("converted container write failed");
}

BlockResult decode_blockwise(const std::vector<uint8_t>& data, int rows, int cols,
                             const std::string& reconstruction_path,
                             const std::string& converted_path, int first_rate) {
    if (rows <= 0 || cols <= 0 || rows % 128 || cols % 128) throw std::runtime_error("invalid matrix geometry");
    if (first_rate < 24 || first_rate > 56 || first_rate % 2) throw std::runtime_error("invalid first PAIR1 rate");
    if (data.size() < 4) throw std::runtime_error("truncated stream");
    const size_t scale_bytes = load32(data.data());
    const size_t tile_count = size_t(rows / 16) * (cols / 16);
    MapResult rates = decode_map(data.data() + 4, data.size() - 4, tile_count, 5);
    if (rates.bytes + 4 > data.size()) throw std::runtime_error("rate map overruns stream");
    MapResult representations = decode_map(data.data() + 4 + rates.bytes, data.size() - 4 - rates.bytes, tile_count, 2);
    for (uint16_t flag : representations.selection)
        if (flag != 0) throw std::runtime_error("custom representation is not fixed-table input");
    size_t position = 4 + rates.bytes + representations.bytes;
    std::vector<size_t> offsets(tile_count);
    for (size_t tile = 0; tile < tile_count; ++tile) {
        const int option = rates.selection[tile];
        if (option > 4) throw std::runtime_error("unsupported PAIR1 rate option in stream");
        offsets[tile] = position;
        position += 2 * size_t(first_rate + 2 * option);
        if (position > data.size()) throw std::runtime_error("truncated PAIR1 payload");
    }
    if (position + scale_bytes != data.size()) throw std::runtime_error("missing or trailing scale bytes");
    const size_t raw_scale_bytes = 2 * size_t(rows + cols);
    std::vector<uint8_t> raw_scales(raw_scale_bytes);
    uLongf output_size = raw_scale_bytes;
    if (uncompress(raw_scales.data(), &output_size, data.data() + position, scale_bytes) != Z_OK ||
        output_size != raw_scale_bytes) throw std::runtime_error("invalid compressed scales");
    std::ofstream reconstruction(reconstruction_path, std::ios::binary);
    if (!reconstruction) throw std::runtime_error("cannot create blockwise reconstruction");
    std::vector<float> tiles(64 * 256), inner(128 * 128), transposed(128 * 128), public_block(128 * 128);
    const int tile_cols = cols / 16;
    for (int br = 0; br < rows; br += 128) {
        for (int bc = 0; bc < cols; bc += 128) {
            for (int tr = 0; tr < 8; ++tr) {
                for (int tc = 0; tc < 8; ++tc) {
                    const int tile = (br / 16 + tr) * tile_cols + bc / 16 + tc;
                    const int option = rates.selection[tile];
                    const int rate = first_rate + 2 * option;
                    std::array<uint16_t, 128> states{};
                    std::array<float, 256> decoded{};
                    decode_tile(data.data() + offsets[tile], rate, states, decoded);
                    std::copy(decoded.begin(), decoded.end(), tiles.begin() + (tr * 8 + tc) * 256);
                }
            }
            for (int i = 0; i < 128; ++i)
                for (int j = 0; j < 128; ++j) {
                    const int tile = (i / 16) * 8 + j / 16;
                    inner[i * 128 + j] = tiles[size_t(tile) * 256 + (i % 16) * 16 + j % 16];
                }
            for (int r = 0; r < 128; ++r)
                for (int c = 0; c < 128; ++c) transposed[c * 128 + r] = inner[r * 128 + c];
            fwht(transposed, 128, 128);
            inner = transposed;
            transposed.resize(128 * 128);
            for (int r = 0; r < 128; ++r)
                for (int c = 0; c < 128; ++c) transposed[r * 128 + c] = inner[c * 128 + r];
            inner = transposed;
            for (int r = 0; r < 128; ++r)
                for (int c = 0; c < 128; ++c) inner[r * 128 + c] *= f32(load16(raw_scales.data() + 2 * (br + r)));
            fwht(inner, 128, 128);
            public_block = inner;
            for (int r = 0; r < 128; ++r)
                for (int c = 0; c < 128; ++c) public_block[r * 128 + c] *= f32(load16(raw_scales.data() + 2 * (rows + bc + c)));
            for (int r = 0; r < 128; ++r) {
                reconstruction.seekp((size_t(br + r) * cols + bc) * sizeof(float));
                reconstruction.write(reinterpret_cast<const char*>(public_block.data() + r * 128), 128 * sizeof(float));
            }
        }
    }
    if (!reconstruction) throw std::runtime_error("blockwise reconstruction write failed");
    write_converted(converted_path, rows, cols, data, rates.selection, offsets, raw_scales, first_rate);
    return {data.size() + tiles.size() * sizeof(float) + inner.size() * sizeof(float) +
            transposed.size() * sizeof(float) + public_block.size() * sizeof(float) + raw_scales.size() +
            rates.selection.size() * sizeof(uint16_t) + representations.selection.size() * sizeof(uint16_t) +
            offsets.size() * sizeof(size_t)};
}

}  // namespace

int VARIABLE_READER_ENTRY(int argc, char** argv) {
    try {
        if (argc != 6 && argc != 7) {
            std::cerr << "usage: native_variable_reader STREAM ROWS COLS RECONSTRUCTION_F32 CONVERTED_VPAIR [FIRST_RATE]\n";
            return 2;
        }
        const std::string stream_path = argv[1], reconstruction_path = argv[4], converted_path = argv[5];
        const int rows = std::stoi(argv[2]), cols = std::stoi(argv[3]);
        const int first_rate = argc == 7 ? std::stoi(argv[6]) : 24;
        const auto data = read_file(stream_path);
        const auto started = std::chrono::steady_clock::now();
        BlockResult result = decode_blockwise(data, rows, cols, reconstruction_path, converted_path, first_rate);
        const double milliseconds = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
        rusage usage{};
        getrusage(RUSAGE_SELF, &usage);
        std::cout << "{\"stream\":\"" << stream_path << "\",\"rows\":" << rows << ",\"cols\":" << cols
                  << ",\"stream_bytes\":" << data.size() << ",\"workspace_bytes\":" << result.workspace_bytes
                  << ",\"decode_ms\":" << milliseconds << ",\"max_rss_kb\":" << usage.ru_maxrss
                  << ",\"converted_path\":\"" << converted_path << "\"}\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "native_variable_reader: " << error.what() << "\n";
        return 1;
    }
}
