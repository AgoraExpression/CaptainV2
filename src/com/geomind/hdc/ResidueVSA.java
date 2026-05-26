package com.geomind.hdc;

/**
 * Residue hyperdimensional computing (Kymn, Frady, Olshausen, Kanerva) &mdash; the binding-wall fix.
 *
 * <p>The resonator chokes past ~4 jointly-unknown factors (a spin-glass phase transition). Residue
 * VSA sidesteps it entirely. An integer {@code x} is encoded by its residues against a set of
 * pairwise-coprime moduli: for modulus {@code m_i} with base atom {@code z_i}, the residue
 * {@code x mod m_i} is the cyclic shift {@code rho^(x mod m_i)(z_i)}. The full code is the
 * <b>bundle</b> of those shifted bases.</p>
 *
 * <p>Because it is a bundle, each residue is recovered <b>independently</b> &mdash; clean up the code
 * against that modulus's tiny codebook {@code {rho^0 z_i, ..., rho^(m_i-1) z_i}} &mdash; with no joint
 * search. The Chinese Remainder Theorem reassembles {@code x}. So a value range of
 * {@code product(m_i)} is represented in one vector and decoded in {@code sum(m_i)} independent
 * cleanups. The search space multiplies; the work only adds. Pure integer/bitwise.</p>
 */
public final class ResidueVSA {

    private final int dimension;
    private final int[] moduli;
    private final Hypervector[] base;
    private final long range; // product of the moduli = number of distinct representable values

    public ResidueVSA(int dimension, int[] moduli, long seed) {
        this.dimension = dimension;
        this.moduli = moduli.clone();
        Hyperspace space = new Hyperspace(dimension, seed);
        this.base = new Hypervector[moduli.length];
        for (int i = 0; i < moduli.length; i++) base[i] = space.atom();
        long m = 1; for (int k : moduli) m *= k;
        this.range = m;
    }

    public long range() { return range; }
    public int[] moduli() { return moduli.clone(); }

    /** Encode an integer as the bundle of its permutation-stamped residues. */
    public Hypervector encode(long x) {
        Hypervector[] parts = new Hypervector[moduli.length];
        for (int i = 0; i < moduli.length; i++) parts[i] = base[i].permute((int) (Math.floorMod(x, moduli[i])));
        return Hypervector.bundle(parts);
    }

    /** Decode: recover each residue independently by cleanup, then reassemble with CRT. */
    public long decode(Hypervector code) {
        int[] r = new int[moduli.length];
        for (int i = 0; i < moduli.length; i++) {
            int best = 0; double bestSim = Double.NEGATIVE_INFINITY;
            for (int v = 0; v < moduli[i]; v++) {
                double s = code.similarity(base[i].permute(v));
                if (s > bestSim) { bestSim = s; best = v; }
            }
            r[i] = best;
        }
        return crt(r, moduli);
    }

    // ----- Chinese Remainder Theorem (pairwise-coprime moduli) -------------------------------

    static long crt(int[] r, int[] m) {
        long M = 1; for (int x : m) M *= x;
        long result = 0;
        for (int i = 0; i < m.length; i++) {
            long Mi = M / m[i];
            long yi = modInverse(Math.floorMod(Mi, m[i]), m[i]);
            long term = (Math.floorMod((long) r[i] * Mi, M) * yi) % M;
            result = (result + term) % M;
        }
        return Math.floorMod(result, M);
    }

    private static long modInverse(long a, long m) {
        long[] g = egcd(Math.floorMod(a, m), m);
        return Math.floorMod(g[1], m); // g[1] is the coefficient of a (the inverse)
    }

    private static long[] egcd(long a, long b) {
        if (b == 0) return new long[]{a, 1, 0};
        long[] r = egcd(b, a % b);
        return new long[]{r[0], r[2], r[1] - (a / b) * r[2]};
    }
}
