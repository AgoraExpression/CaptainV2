package com.geomind.hdc;

import java.util.random.RandomGenerator;
import java.util.random.RandomGeneratorFactory;

/**
 * A hyperdimensional vector space: a fixed dimensionality plus a seeded random source.
 *
 * <p>This is the context every program starts from. It hands out fresh quasi-orthogonal
 * "atomic" vectors (the indivisible symbols of the system) and forwards the algebra so
 * callers never have to thread the dimension around by hand. Construct it with an explicit
 * seed and every run is bit-for-bit reproducible.</p>
 */
public final class Hyperspace {

    /** A solid default: 10,240 bits. Large enough for tens of thousands of near-orthogonal
     *  symbols, word-aligned for clean packing. */
    public static final int DEFAULT_DIMENSION = 10_240;

    private final int dimension;
    private final RandomGenerator rng;

    /**
     * Creates a space of the given dimension seeded for reproducibility.
     *
     * @param dimension number of bits (positive multiple of 64)
     * @param seed      RNG seed
     */
    public Hyperspace(int dimension, long seed) {
        // L64X128MixRandom: high quality, fast, splittable family. Seeded for determinism.
        this.rng = RandomGeneratorFactory.of("L64X128MixRandom").create(seed);
        this.dimension = dimension;
        // Validate dimension early by minting one throwaway vector.
        Hypervector.random(dimension, this.rng);
    }

    /** Creates a {@link #DEFAULT_DIMENSION}-bit space with the given seed. */
    public Hyperspace(long seed) {
        this(DEFAULT_DIMENSION, seed);
    }

    /** @return a fresh, independent, quasi-orthogonal atomic hypervector */
    public Hypervector atom() {
        return Hypervector.random(dimension, rng);
    }

    /** @return the dimensionality of this space */
    public int dimension() {
        return dimension;
    }

    /** Convenience: majority-bundle several vectors (see {@link Hypervector#bundle}). */
    public Hypervector bundle(Hypervector... vectors) {
        return Hypervector.bundle(vectors);
    }
}
