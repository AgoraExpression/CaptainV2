package com.geomind.hdc;

import java.util.ArrayList;
import java.util.List;
import java.util.random.RandomGenerator;
import java.util.random.RandomGeneratorFactory;

/**
 * Proves the settling organ: (1) attractor denoising/capacity, (2) the deliberation move &mdash; a
 * blended, ambiguous probe collapses to ONE coherent stored thought instead of a blur.
 */
public final class HopfieldDemo {

    public static void main(String[] args) {
        int dim = Hyperspace.DEFAULT_DIMENSION;
        long seed = 20260521L;
        RandomGenerator rng = RandomGeneratorFactory.of("L64X128MixRandom").create(seed);

        System.out.println("==================================================");
        System.out.println(" HOPFIELD / DAM  -- the settling organ (deliberation)");
        System.out.printf ("   dim=%,d  (classic capacity ~0.14*D = %,d patterns)%n", dim, (int) (0.14 * dim));
        System.out.println("==================================================");

        denoising(dim, rng);
        deliberation(dim, rng);

        System.out.println();
        System.out.println("Settling = energy descent to the nearest attractor. A turbulent impulse is");
        System.out.println("held, iterated, and resolved to a coherent thought before anything is said.");
    }

    /** Store K patterns; corrupt one; settle; did it land back on the original? */
    private static void denoising(int dim, RandomGenerator rng) {
        System.out.println();
        System.out.println("1. ATTRACTOR DENOISING / CAPACITY  (recover a corrupted pattern by settling)");
        System.out.println("   stored |  20% noise | 35% noise | avg iters");
        int[] counts = {50, 200, 800};
        int queries = 20;
        for (int K : counts) {
            HopfieldMemory net = new HopfieldMemory(dim);
            List<Hypervector> store = new ArrayList<>();
            for (int i = 0; i < K; i++) { Hypervector v = Hypervector.random(dim, rng); store.add(v); net.store(v); }
            double[] acc = new double[2]; long iters = 0; int trials = 0;
            double[] noises = {0.20, 0.35};
            for (int n = 0; n < noises.length; n++) {
                int correct = 0;
                for (int q = 0; q < queries; q++) {
                    int idx = rng.nextInt(K);
                    HopfieldMemory.Settled s = net.settle(corrupt(store.get(idx), noises[n], rng), 30);
                    iters += s.iterations(); trials++;
                    if (net.nearestIndex(s.state()) == idx) correct++;
                }
                acc[n] = 100.0 * correct / queries;
            }
            System.out.printf("   %5d  |   %5.1f%%   |  %5.1f%%   |   %.1f%n", K, acc[0], acc[1], (double) iters / trials);
        }
        System.out.println("   (one-shot cleanup already denoises; settling adds basin descent + blend resolution)");
    }

    /** Blend two patterns into an ambiguous probe; settling should DECIDE on one of them. */
    private static void deliberation(int dim, RandomGenerator rng) {
        System.out.println();
        System.out.println("2. DELIBERATION  (an ambiguous blend collapses to ONE coherent thought)");
        int K = 100, trials = 40;
        HopfieldMemory net = new HopfieldMemory(dim);
        List<Hypervector> store = new ArrayList<>();
        for (int i = 0; i < K; i++) { Hypervector v = Hypervector.random(dim, rng); store.add(v); net.store(v); }

        int resolvedToMember = 0; double settledSimSum = 0;
        for (int t = 0; t < trials; t++) {
            int a = rng.nextInt(K), b; do { b = rng.nextInt(K); } while (b == a);
            Hypervector blend = Hypervector.bundle(store.get(a), store.get(b)); // ~0.75 to each: genuinely ambiguous
            HopfieldMemory.Settled s = net.settle(blend, 30);
            int landed = net.nearestIndex(s.state());
            double sim = s.state().similarity(store.get(landed));
            settledSimSum += sim;
            if (landed == a || landed == b) resolvedToMember++;
        }
        System.out.printf("   blended %d ambiguous pairs (each ~0.75 similar to both options)%n", trials);
        System.out.printf("   collapsed onto one of the two originals : %.1f%%%n", 100.0 * resolvedToMember / trials);
        System.out.printf("   similarity of settled state to its attractor : %.3f  (1.0 = a clean, decided thought)%n",
                settledSimSum / trials);
        System.out.println("   (a mirror would stay a 0.75 blur; a mind settles to one side and commits)");
    }

    private static Hypervector corrupt(Hypervector v, double frac, RandomGenerator rng) {
        long[] mask = new long[v.dimension() / 64];
        for (int b = 0; b < v.dimension(); b++) if (rng.nextDouble() < frac) mask[b >>> 6] |= (1L << (b & 63));
        return v.bind(Hypervector.of(v.dimension(), mask));
    }
}
