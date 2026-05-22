package com.geomind.hdc;

import java.util.random.RandomGenerator;
import java.util.random.RandomGeneratorFactory;

/**
 * Kanerva's Sparse Distributed Memory (1988): a content-addressable memory built from a
 * fixed bank of random "hard locations".
 *
 * <p>Writing a {@code data} vector at an {@code address} spreads it across the hard
 * locations <em>nearest</em> the address, each of which keeps a per-bit bipolar counter.
 * Reading at an address sums the counters of the nearest locations and takes the sign.
 * Because each item is stored redundantly across many locations and each location holds a
 * blend of many items, the memory <b>denoises</b> (a corrupted cue still reads back the
 * clean value) and has graceful <b>capacity</b>: it holds far more items than it has
 * locations, degrading smoothly rather than failing, exactly like associative recall in a
 * brain.</p>
 *
 * <p>Unlike a plain list of memories, the storage here is <b>fixed-size</b> &mdash; it does
 * not grow per item. It is the scalable, sharper memory layer.</p>
 *
 * <p>This implementation activates the {@code k} nearest hard locations per access (robust
 * across dimensions, no radius tuning needed).</p>
 */
public final class SparseDistributedMemory {

    private final int dimension;
    private final int activation;          // k: hard locations touched per access
    private final Hypervector[] addresses; // the fixed random address bank
    private final short[][] counters;      // per-location, per-bit bipolar tallies

    /**
     * @param dimension   bit width (matches your hypervectors)
     * @param locations   number of hard locations (the memory's physical size)
     * @param activation  how many nearest locations each read/write touches (e.g. ~1% of
     *                    locations; larger = more redundancy/denoising, slower)
     * @param seed        RNG seed for the address bank (reproducible)
     */
    public SparseDistributedMemory(int dimension, int locations, int activation, long seed) {
        if (activation <= 0 || activation > locations) {
            throw new IllegalArgumentException("activation must be in [1, locations]");
        }
        this.dimension = dimension;
        this.activation = activation;
        RandomGenerator rng = RandomGeneratorFactory.of("L64X128MixRandom").create(seed);
        this.addresses = new Hypervector[locations];
        for (int i = 0; i < locations; i++) {
            this.addresses[i] = Hypervector.random(dimension, rng);
        }
        this.counters = new short[locations][dimension];
    }

    /** Stores {@code data} at {@code address} (use the same vector for both to autoassociate). */
    public void write(Hypervector address, Hypervector data) {
        for (int loc : nearest(address)) {
            short[] c = counters[loc];
            for (int b = 0; b < dimension; b++) {
                int v = c[b] + (data.getBit(b) ? 1 : -1);
                // clamp to short range; saturation is fine and keeps memory compact
                c[b] = (short) Math.max(Short.MIN_VALUE, Math.min(Short.MAX_VALUE, v));
            }
        }
    }

    /** Reads the value stored near {@code address}: sum the nearest counters, take the sign. */
    public Hypervector read(Hypervector address) {
        int[] acc = new int[dimension];
        for (int loc : nearest(address)) {
            short[] c = counters[loc];
            for (int b = 0; b < dimension; b++) {
                acc[b] += c[b];
            }
        }
        long[] words = new long[dimension / 64];
        for (int b = 0; b < dimension; b++) {
            if (acc[b] > 0) {
                words[b >>> 6] |= (1L << (b & 63));
            }
        }
        return Hypervector.of(dimension, words);
    }

    /** Indices of the {@code activation} hard locations closest (in Hamming distance) to the address. */
    private int[] nearest(Hypervector address) {
        int n = addresses.length;
        int[] dist = new int[n];
        for (int i = 0; i < n; i++) {
            dist[i] = address.hammingDistance(addresses[i]);
        }
        // partial selection of the k smallest
        int[] idx = new int[n];
        for (int i = 0; i < n; i++) idx[i] = i;
        for (int s = 0; s < activation; s++) {
            int min = s;
            for (int i = s + 1; i < n; i++) {
                if (dist[idx[i]] < dist[idx[min]]) min = i;
            }
            int tmp = idx[s]; idx[s] = idx[min]; idx[min] = tmp;
        }
        int[] out = new int[activation];
        System.arraycopy(idx, 0, out, 0, activation);
        return out;
    }

    public int locations() {
        return addresses.length;
    }

    public int dimension() {
        return dimension;
    }
}
