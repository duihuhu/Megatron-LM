#pragma once

#include <array>
#include <stdexcept>
#include <isa-l/erasure_code.h>

namespace ckpt_eccheck {

// Each logical four-rig group encodes the even pair (d0,d2). Odd rigs
// retain d1/d3 and replicate their even partner's parity after exchange.
struct Code {
    std::array<unsigned char, 8> matrix{};
    std::array<unsigned char, 128> save_tables{};
    std::array<unsigned char, 128> hw1_tables{};
    std::array<unsigned char, 256> hw2_tables{};

    Code() {
        gf_gen_rs_matrix(matrix.data(), 4, 2);
        auto* parity = matrix.data() + 4; // Skip the two systematic rows.
        // Expanded tables are opaque: GFNI dispatch can use a different stride
        // than the classic 32-byte representation. Each job encodes k=1/rows=1,
        // so initialize each scalar table with that exact shape too.
        for (int row = 0; row < 2; ++row)
            for (int column = 0; column < 2; ++column)
                ec_init_tables(1, 1, &parity[row * 2 + column],
                               save_tables.data() + (row * 2 + column) * 32);
        const unsigned char determinant =
            gf_mul(parity[0], parity[3]) ^ gf_mul(parity[1], parity[2]);
        if (!determinant) throw std::runtime_error("ECCheck: singular parity matrix");
        // Sources by rig: p0, d1, p2, d3. Recover d2 from p0/p2;
        // the other lane preserves d3 for restoring rig2's partner copy.
        std::array<unsigned char, 4> coefficients{
            gf_mul(parity[2], gf_inv(determinant)), 0,
            gf_mul(parity[0], gf_inv(determinant)), 1};
        for (int rig = 0; rig < 4; ++rig)
            ec_init_tables(1, 1, &coefficients[rig], hw1_tables.data() + rig * 32);
        // HW2 survivors provide d0 and p2=c*d0+d*d2. Lane 0 recovers
        // d2; lane 1 reconstructs p0=a*d0+b*d2. Odd-pair parity is not
        // used for state recovery, but keeps the same encode/XOR pipeline.
        const unsigned char inv_d = gf_inv(parity[3]);
        std::array<unsigned char, 8> two_failure_coefficients{
            gf_mul(parity[2], inv_d), parity[0], inv_d, parity[1],
            static_cast<unsigned char>(parity[0] ^ gf_mul(parity[1], gf_mul(parity[2], inv_d))),
            parity[2], gf_mul(parity[1], inv_d), parity[3]};
        for (int lane = 0; lane < 2; ++lane)
            for (int rig = 0; rig < 4; ++rig)
                ec_init_tables(1, 1, &two_failure_coefficients[lane * 4 + rig],
                               hw2_tables.data() + (lane * 4 + rig) * 32);
        // Catch backend/table-layout mismatches before any checkpoint is saved.
        for (int row = 0; row < 2; ++row) {
            for (int rig : {0, 2}) {
                std::array<unsigned char, 64> input{}, output{};
                input.fill(133);
                unsigned char* sources[] = {input.data()};
                unsigned char* destinations[] = {output.data()};
                ec_encode_data(64, 1, 1, save_table(rig, row), sources, destinations);
                const auto expected = gf_mul(parity[row * 2 + rig / 2], 133);
                for (auto actual : output)
                    if (actual != expected)
                        throw std::runtime_error("ECCheck: ISA-L scalar table self-check failed");
            }
        }
    }

    unsigned char* save_table(int rig, int row) {
        if (rig < 0 || rig >= 4 || row < 0 || row >= 2)
            throw std::invalid_argument("ECCheck: invalid logical rig or parity row");
        return save_tables.data() + (row * 2 + rig / 2) * 32;
    }

    unsigned char* hw1_table(int rig) {
        if (rig < 0 || rig >= 4)
            throw std::invalid_argument("ECCheck: invalid logical recovery rig");
        return hw1_tables.data() + rig * 32;
    }

    unsigned char* hw2_table(int rig, int lane) {
        if (rig < 0 || rig >= 4 || lane < 0 || lane >= 2)
            throw std::invalid_argument("ECCheck: invalid HW2 rig or lane");
        return hw2_tables.data() + (lane * 4 + rig) * 32;
    }
};

} // namespace ckpt_eccheck
