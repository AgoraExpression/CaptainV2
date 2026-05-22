package com.geomind.hdc;

import java.util.ArrayList;
import java.util.List;
import java.util.random.RandomGenerator;
import java.util.random.RandomGeneratorFactory;

/**
 * Demonstrates Sparse Distributed Memory: store many items in a fixed-size memory, then
 * recall them from corrupted cues. Shows two things SDM is prized for:
 *
 * <ol>
 *   <li><b>Denoising</b> &mdash; a heavily corrupted cue still reads back the clean item.</li>
 *   <li><b>Graceful capacity</b> &mdash; one fixed memory holds far more items than it has
 *       hard locations, and accuracy fades smoothly as it fills rather than collapsing.</li>
 * </ol>
 */
public final class SdmDemo {

    public static void main(String[] args) {
        int dimension = Hyperspace.DEFAULT_DIMENSION;
        int locations = 1500;
        int activation = 18;     // ~1.2% of locations per access
        long seed = 20260520L;

        RandomGenerator rng = RandomGeneratorFactory.of("L64X128MixRandom").create(seed);

        System.out.println("==================================================");
        System.out.println(" SPARSE DISTRIBUTED MEMORY  (Kanerva)");
        System.out.printf ("   dim=%,d  locations=%,d  activation=%d (%.1f%%)%n",
                dimension, locations, activation, 100.0 * activation / locations);
        System.out.println("==================================================");

        denoisingTest(dimension, locations, activation, seed, rng);
        capacityTest(dimension, locations, activation, seed, rng);

        System.out.println();
        System.out.println("SDM is a FIXED-SIZE memory that holds many items, recalls from");
        System.out.println("corrupted cues, and degrades gracefully -- the sharper, scalable");
        System.out.println("memory layer, all in CPU bit/integer ops.");
    }

    /** Store items, recall them from increasingly noisy cues. */
    private static void denoisingTest(int dim, int loc, int act, long seed, RandomGenerator rng) {
        System.out.println();
        System.out.println("1. DENOISING  (store 100 items, recall from corrupted cues)");
        System.out.println("--------------------------------------------------");

        SparseDistributedMemory sdm = new SparseDistributedMemory(dim, loc, act, seed);
        int items = 100;
        List<Hypervector> store = new ArrayList<>();
        for (int i = 0; i < items; i++) {
            Hypervector v = Hypervector.random(dim, rng);
            store.add(v);
            sdm.write(v, v); // autoassociative
        }

        double[] noises = {0.10, 0.20, 0.30, 0.40};
        System.out.println("   bits flipped |  SDM recall accuracy");
        for (double noise : noises) {
            int correct = 0;
            for (int i = 0; i < items; i++) {
                Hypervector cue = corrupt(store.get(i), noise, rng);
                Hypervector out = sdm.read(cue);
                if (nearestIndex(out, store) == i) {
                    correct++;
                }
            }
            System.out.printf("      %3.0f%%      |     %5.1f%%%n", noise * 100, 100.0 * correct / items);
        }
        System.out.println("   (a plain cue compared directly degrades fast; SDM reconstructs the clean item)");
    }

    /** Fill the memory with more and more items; watch accuracy fade smoothly. */
    private static void capacityTest(int dim, int loc, int act, long seed, RandomGenerator rng) {
        System.out.println();
        System.out.println("2. CAPACITY  (one " + loc + "-location memory, more and more items)");
        System.out.println("--------------------------------------------------");
        System.out.println("   items stored | recall @ 20% noise");
        int[] counts = {50, 100, 200, 400, 800};
        for (int m : counts) {
            SparseDistributedMemory sdm = new SparseDistributedMemory(dim, loc, act, seed);
            List<Hypervector> store = new ArrayList<>();
            for (int i = 0; i < m; i++) {
                Hypervector v = Hypervector.random(dim, rng);
                store.add(v);
                sdm.write(v, v);
            }
            int correct = 0;
            for (int i = 0; i < m; i++) {
                Hypervector out = sdm.read(corrupt(store.get(i), 0.20, rng));
                if (nearestIndex(out, store) == i) correct++;
            }
            System.out.printf("     %4d      |     %5.1f%%%n", m, 100.0 * correct / m);
        }
        System.out.println("   (fixed-size memory, no per-item growth -- it fills and fades, like recall)");
    }

    /** Flip approximately {@code fraction} of the bits at random. */
    private static Hypervector corrupt(Hypervector v, double fraction, RandomGenerator rng) {
        long[] mask = new long[v.dimension() / 64];
        for (int b = 0; b < v.dimension(); b++) {
            if (rng.nextDouble() < fraction) {
                mask[b >>> 6] |= (1L << (b & 63));
            }
        }
        return v.bind(Hypervector.of(v.dimension(), mask)); // XOR flips the masked bits
    }

    private static int nearestIndex(Hypervector q, List<Hypervector> store) {
        int best = -1;
        double bestSim = Double.NEGATIVE_INFINITY;
        for (int i = 0; i < store.size(); i++) {
            double s = q.similarity(store.get(i));
            if (s > bestSim) { bestSim = s; best = i; }
        }
        return best;
    }
}
