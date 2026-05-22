package com.geomind.hdc;

import java.util.Arrays;
import java.util.random.RandomGenerator;

/**
 * An immutable binary hypervector ("binary spatter code", after Kanerva).
 *
 * <p>Each hypervector is a fixed-length string of {@code dimension} bits, packed into a
 * {@code long[]} for speed. In hyperdimensional computing every concept, role, value and
 * record is represented as one of these vectors. Meaning is not stored in any single bit;
 * it is distributed holographically across all of them. Two independently random
 * hypervectors are, with overwhelming probability, almost exactly half their bits apart —
 * i.e. they are <em>quasi-orthogonal</em>. Distinction is the substrate.</p>
 *
 * <p>The algebra is three operations:</p>
 * <ul>
 *   <li><b>bind</b> ({@link #bind}) &mdash; bitwise XOR. Associates two concepts into a new
 *       vector dissimilar to both. XOR is its own inverse, so binding is trivially
 *       reversible: {@code a.bind(b).bind(b) == a}. Used to attach a value to a role.</li>
 *   <li><b>bundle</b> ({@link #bundle}) &mdash; bitwise majority vote across many vectors.
 *       Superposes a set into a single vector that is <em>similar</em> to each member.
 *       Used to combine role/value pairs into one record.</li>
 *   <li><b>permute</b> ({@link #permute}) &mdash; cyclic bit rotation. Produces a vector
 *       dissimilar to its input in a reversible, order-preserving way. Used to encode
 *       sequence/position so that {@code (a then b)} differs from {@code (b then a)}.</li>
 * </ul>
 *
 * <p>Similarity is measured by normalized Hamming distance: identical vectors score 1.0,
 * unrelated random vectors score ~0.5.</p>
 *
 * <p>Instances are immutable; every operation returns a new hypervector.</p>
 */
public final class Hypervector {

    /** Number of bits per packing word. */
    private static final int WORD_BITS = 64;

    /** The dimensionality (number of bits). Always a multiple of {@link #WORD_BITS}. */
    private final int dimension;

    /** Packed bits. Bit {@code i} lives in {@code words[i >>> 6]} at position {@code i & 63}. */
    private final long[] words;

    private Hypervector(int dimension, long[] words) {
        this.dimension = dimension;
        this.words = words;
    }

    /**
     * Creates a hypervector that directly wraps the given packed words. The array is
     * defensively copied so the new instance stays immutable.
     *
     * @param dimension number of bits; must be a positive multiple of 64
     * @param words     packed bits; length must equal {@code dimension / 64}
     */
    public static Hypervector of(int dimension, long[] words) {
        requireWordAligned(dimension);
        int expected = dimension / WORD_BITS;
        if (words.length != expected) {
            throw new IllegalArgumentException(
                    "words length " + words.length + " != dimension/64 = " + expected);
        }
        return new Hypervector(dimension, words.clone());
    }

    /**
     * Draws a uniformly random hypervector: every bit is an independent fair coin.
     *
     * @param dimension number of bits; must be a positive multiple of 64
     * @param rng       source of randomness (seed it for reproducible runs)
     */
    public static Hypervector random(int dimension, RandomGenerator rng) {
        requireWordAligned(dimension);
        long[] w = new long[dimension / WORD_BITS];
        for (int i = 0; i < w.length; i++) {
            w[i] = rng.nextLong();
        }
        return new Hypervector(dimension, w);
    }

    /** @return the number of bits in this hypervector */
    public int dimension() {
        return dimension;
    }

    /**
     * Binds this vector with another (bitwise XOR).
     *
     * <p>The result is dissimilar to both inputs but deterministically recoverable:
     * {@code a.bind(b).bind(b)} equals {@code a}. This is how a value is attached to a
     * role (e.g. {@code CURRENCY.bind(DOLLAR)}) and later retrieved.</p>
     *
     * @param other vector of equal dimension
     * @return a new bound hypervector
     */
    public Hypervector bind(Hypervector other) {
        requireSameDimension(other);
        long[] w = new long[words.length];
        for (int i = 0; i < w.length; i++) {
            w[i] = words[i] ^ other.words[i];
        }
        return new Hypervector(dimension, w);
    }

    /**
     * Permutes this vector by a cyclic left rotation of {@code shift} bit positions over
     * the full {@code dimension}-bit ring.
     *
     * <p>Rotation is reversible ({@code v.permute(k).permute(-k) == v}) and the result is
     * quasi-orthogonal to the input, which makes it ideal for encoding order or protecting
     * a vector inside a structure. The implementation is O(dimension); at these sizes that
     * is a few thousand cheap operations, dwarfed by everything else, so it is written for
     * obvious correctness rather than micro-optimization.</p>
     *
     * @param shift number of positions to rotate; may be negative or larger than dimension
     * @return a new permuted hypervector
     */
    public Hypervector permute(int shift) {
        int s = Math.floorMod(shift, dimension);
        if (s == 0) {
            return new Hypervector(dimension, words.clone());
        }
        long[] w = new long[words.length];
        for (int i = 0; i < dimension; i++) {
            if (getBit(i)) {
                int j = i + s;
                if (j >= dimension) {
                    j -= dimension;
                }
                w[j >>> 6] |= (1L << (j & 63));
            }
        }
        return new Hypervector(dimension, w);
    }

    /** @return the bit at position {@code i} as a boolean */
    public boolean getBit(int i) {
        return ((words[i >>> 6] >>> (i & 63)) & 1L) != 0L;
    }

    /** @return a copy of the packed words backing this vector (for serialization) */
    public long[] words() {
        return words.clone();
    }

    /**
     * Hamming distance: the number of bit positions at which the two vectors differ.
     *
     * @param other vector of equal dimension
     * @return distance in {@code [0, dimension]}
     */
    public int hammingDistance(Hypervector other) {
        requireSameDimension(other);
        int d = 0;
        for (int i = 0; i < words.length; i++) {
            d += Long.bitCount(words[i] ^ other.words[i]);
        }
        return d;
    }

    /**
     * Normalized similarity in {@code [0, 1]}: {@code 1.0} for identical vectors,
     * {@code ~0.5} for unrelated random vectors, {@code 0.0} for exact complements.
     *
     * @param other vector of equal dimension
     */
    public double similarity(Hypervector other) {
        return 1.0 - (double) hammingDistance(other) / dimension;
    }

    /**
     * Bundles (superposes) several vectors by per-bit majority vote. The result is similar
     * to every input, so a bundle of role/value bindings becomes a single record vector
     * from which any binding can later be probed.
     *
     * <p>Ties (only possible for an even number of inputs) are broken by a fixed,
     * unbiased, position-dependent pseudo-random rule so results stay reproducible.</p>
     *
     * @param vectors one or more vectors of equal dimension
     * @return the majority-bundled hypervector
     * @throws IllegalArgumentException if no vectors are supplied or dimensions differ
     */
    public static Hypervector bundle(Hypervector... vectors) {
        if (vectors.length == 0) {
            throw new IllegalArgumentException("bundle requires at least one vector");
        }
        if (vectors.length == 1) {
            return new Hypervector(vectors[0].dimension, vectors[0].words.clone());
        }
        int dim = vectors[0].dimension;
        for (Hypervector v : vectors) {
            if (v.dimension != dim) {
                throw new IllegalArgumentException("bundle inputs must share a dimension");
            }
        }
        int n = vectors.length;
        int half = n / 2;
        boolean even = (n & 1) == 0;

        long[] w = new long[dim / WORD_BITS];
        // Tally each bit position across all inputs, then threshold at the majority.
        for (int i = 0; i < dim; i++) {
            int ones = 0;
            for (Hypervector v : vectors) {
                if (v.getBit(i)) {
                    ones++;
                }
            }
            boolean bit;
            if (ones > half) {
                bit = true;
            } else if (ones < half || !even) {
                bit = false;
            } else {
                // Exact tie on an even count: deterministic, ~unbiased coin on the index.
                bit = tieBreak(i);
            }
            if (bit) {
                w[i >>> 6] |= (1L << (i & 63));
            }
        }
        return new Hypervector(dim, w);
    }

    /** Deterministic, position-seeded tie-breaker (SplitMix64 finalizer parity). */
    private static boolean tieBreak(int index) {
        long z = (index * 0x9E3779B97F4A7C15L) + 0x9E3779B97F4A7C15L;
        z = (z ^ (z >>> 30)) * 0xBF58476D1CE4E5B9L;
        z = (z ^ (z >>> 27)) * 0x94D049BB133111EBL;
        z = z ^ (z >>> 31);
        return (z & 1L) != 0L;
    }

    private void requireSameDimension(Hypervector other) {
        if (other.dimension != dimension) {
            throw new IllegalArgumentException(
                    "dimension mismatch: " + dimension + " vs " + other.dimension);
        }
    }

    private static void requireWordAligned(int dimension) {
        if (dimension <= 0 || (dimension % WORD_BITS) != 0) {
            throw new IllegalArgumentException(
                    "dimension must be a positive multiple of " + WORD_BITS + ", got " + dimension);
        }
    }

    @Override
    public boolean equals(Object o) {
        if (this == o) {
            return true;
        }
        if (!(o instanceof Hypervector other)) {
            return false;
        }
        return dimension == other.dimension && Arrays.equals(words, other.words);
    }

    @Override
    public int hashCode() {
        return 31 * dimension + Arrays.hashCode(words);
    }

    @Override
    public String toString() {
        return "Hypervector[" + dimension + " bits]";
    }
}
