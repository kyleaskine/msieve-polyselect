// Independent modular checks for the host and CUDA versions of the same transform.
template <unsigned Groups, bool Wide>
void check_short_case(bool gpu)
{
    constexpr uint32 p[] = {65537, 65539, 65535};
    constexpr uint32 num_p = 3, num_roots = 2, entries = 8;
    constexpr uint64 starts[] = {7, 25, 123, 1234, 2345, 3456};
    uint64 qs[] = {3, p[0], 4294967251ull};
    if constexpr (Wide)
        qs[Groups - 1] = (1ull << 32) + (uint64)p[0] * p[0];
    const uint32 root_counts[] = {2, 3, 2};
    std::vector<SpecialQ> q;
    std::vector<SpecialQHi> hi;
    for (uint32 g = 0; g < Groups; g++) {
        const u128 square = (u128)qs[g] * qs[g];
        for (uint32 r = 0; r < root_counts[g]; r++) {
            u128 qr = (7 + 5 * r) % square;
            if (qs[g] >> 32)
                qr += (u128)1 << 64;
            q.push_back({qs[g], (uint64)square, (uint64)qr});
            hi.push_back({(uint64)(square >> 64), (uint64)(qr >> 64)});
        }
    }
    Batch batch;
    batch.q = q.data();
    batch.num_specialq = (uint32)q.size();
    batch.num_q = Groups;
    const ShortQGroups groups = short_groups(batch);
    const uint32 stride = entries * batch.num_specialq;
    DevBuf<uint32> dev_p;
    DevBuf<uint64> dev_starts;
    DevBuf<SpecialQ> dev_q;
    DevBuf<SpecialQHi> dev_hi;
    DevBuf<int64> dev_out;
    if (gpu) {
        dev_p.reserve(num_p);
        dev_starts.reserve(num_p * num_roots);
        dev_q.reserve(q.size());
        dev_hi.reserve(hi.size());
        S1_CHECK(cudaMemcpy(dev_p.p, p, sizeof(p), cudaMemcpyHostToDevice));
        S1_CHECK(cudaMemcpy(dev_starts.p, starts, sizeof(starts), cudaMemcpyHostToDevice));
        S1_CHECK(cudaMemcpy(dev_q.p, q.data(), q.size() * sizeof(SpecialQ), cudaMemcpyHostToDevice));
        S1_CHECK(cudaMemcpy(dev_hi.p, hi.data(), hi.size() * sizeof(SpecialQHi), cudaMemcpyHostToDevice));
        dev_out.reserve(stride * 5);
    }

    for (uint32 planes : {1u, 2u, 5u})
        for (bool quarter : {false, true}) {
            if (quarter && planes != 1)
                continue;
            for (uint32 tile_size : {1u, 2u, 4u, 8u}) {
                std::vector<int64> output(stride * planes, planes == 1 ? 99 : 0);
                for (uint32 i = 0; i < output.size(); i++)
                    if (i % entries >= num_p * num_roots)
                        output[i] = 99; // An adjacent progression group owns these slots.
                const uint32 tiles = (batch.num_specialq + tile_size - 1) / tile_size;
                auto general = output;
                for (uint32 tile = 0; tile < tiles; tile++)
                    for (uint32 pi = 0; pi < num_p; pi++)
                        trans_pp64_r64<false, Wide>(pi, tile, p, num_p, starts, num_roots, nullptr,
                            general.data(), q.data(), hi.data(), batch.num_specialq, tile_size, entries,
                            0, planes, quarter);
                if (gpu) {
                    S1_CHECK(cudaMemcpy(dev_out.p, output.data(), output.size() * sizeof(int64),
                                         cudaMemcpyHostToDevice));
                    k_trans_pp64_short<Groups, Wide><<<dim3(1, tiles + 1), 32>>>(
                        dev_p.p, num_p, dev_starts.p, num_roots, dev_out.p, dev_q.p, dev_hi.p, groups,
                        batch.num_specialq, tile_size, entries, planes, quarter);
                    S1_CHECK(cudaGetLastError());
                    S1_CHECK(cudaMemcpy(output.data(), dev_out.p, output.size() * sizeof(int64),
                                         cudaMemcpyDeviceToHost));
                } else {
                    for (uint32 tile = 0; tile <= tiles; tile++)
                        for (uint32 pi = 0; pi < num_p; pi++)
                            trans_pp64_r64_short<Groups, Wide>(pi, tile, p, num_p, starts, num_roots, output.data(),
                                q.data(), hi.data(), groups, batch.num_specialq, tile_size, entries,
                                planes, quarter);
                }
                if (output != general)
                    throw std::runtime_error("synthetic short transform differs from general output");

                for (uint32 r = 0; r < q.size(); r++)
                    for (uint32 i = 0; i < num_p * num_roots; i++) {
                        const uint32 progression = p[i % num_p];
                        const uint64 pp = (uint64)progression * progression;
                        const uint64 qr = (uint64)(((u128)hi[r].root_hi << 64 | q[r].root_lo) % pp);
                        const uint64 qq = (uint64)(((u128)q[r].p * q[r].p) % pp);
                        for (uint32 plane = 0; plane < planes; plane++) {
                            const int64 key = output[plane * stride + r * entries + i];
                            if (std::gcd((uint64)progression, q[r].p) != 1) {
                                if (key != 0)
                                    throw std::runtime_error("short transform did not clear a noncoprime slot");
                                continue;
                            }
                            const int64 modulus = (int64)pp;
                            const int64 lo = planes == 1 ? -(int64)(pp / (quarter ? 4 : 2)) :
                                ((int64)plane - (int64)(planes / 2)) * modulus;
                            const int64 residue = key % modulus;
                            const uint64 positive = residue < 0 ? residue + modulus : residue;
                            if (key < lo || key >= lo + modulus ||
                                (((u128)positive * qq % pp) + qr) % pp != starts[i])
                                throw std::runtime_error("short transform failed the exact modular equation");
                        }
                    }
            }
        }
}

void check_short_transform(bool gpu)
{
    check_short_case<1, false>(gpu);
    check_short_case<2, false>(gpu);
    check_short_case<3, false>(gpu);
    check_short_case<1, true>(gpu);
    check_short_case<2, true>(gpu);
    check_short_case<3, true>(gpu);
    printf("short transform exact checks passed on %s\n", gpu ? "CUDA" : "host");
}
