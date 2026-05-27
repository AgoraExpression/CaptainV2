package com.geomind.hdc;

import java.util.ArrayList;
import java.util.List;
import java.util.random.RandomGenerator;
import java.util.random.RandomGeneratorFactory;

/**
 * Frontier idea -- heteroassociative Hopfield / sequence chains. A sequence A&rarr;B&rarr;C&hellip; is
 * stored as one "transition bundle": {@code bundle( ρ(item_i) ⊕ item_{i+1} )}. The successor of X is
 * recalled by {@code chain ⊕ ρ(X)} cleaned up to the nearest item. Replaying from the start should
 * walk the whole chain. Pure bind/permute/bundle/cleanup.
 *
 * <p>Honest test: capacity. For a chain of length L crammed into one vector, how much of it replays
 * correctly (errors compound as you follow the chain)? This is the temporal cousin of the dependency
 * capacity test, and it bounds how long a sequence VSA can store-and-replay holographically.</p>
 */
public final class ChainDemo {

    public static void main(String[] args) {
        int dim = Hyperspace.DEFAULT_DIMENSION;
        long seed = 20260527L;
        Hyperspace space = new Hyperspace(dim, seed);
        RandomGenerator rng = RandomGeneratorFactory.of("L64X128MixRandom").create(seed);

        int VOCAB = 1000;
        ItemMemory items = new ItemMemory();
        Hypervector[] v = new Hypervector[VOCAB];
        for (int i = 0; i < VOCAB; i++) { v[i] = space.atom(); items.put("i" + i, v[i]); }

        System.out.println("==================================================");
        System.out.println(" HETEROASSOCIATIVE SEQUENCE CHAINS -- replay capacity");
        System.out.printf ("   dim=%,d, vocab=%,d (chance %.2f%%)%n", dim, VOCAB, 100.0 / VOCAB);
        System.out.println("==================================================");
        System.out.println("   chain length | correct replay steps (follow from start)");

        int trials = 300;
        for (int L : new int[]{3, 5, 8, 12, 16, 20, 30}) {
            long correct = 0, steps = 0;
            for (int t = 0; t < trials; t++) {
                int[] chain = new int[L];
                for (int i = 0; i < L; i++) chain[i] = rng.nextInt(VOCAB);
                // build transition bundle
                List<Hypervector> trans = new ArrayList<>();
                for (int i = 0; i + 1 < L; i++) trans.add(v[chain[i]].permute(1).bind(v[chain[i + 1]]));
                Hypervector chainVec = Hypervector.bundle(trans.toArray(new Hypervector[0]));
                // replay from the start, following recovered successors
                int cur = chain[0];
                for (int i = 0; i + 1 < L; i++) {
                    Hypervector probe = chainVec.bind(v[cur].permute(1));
                    ItemMemory.Match m = items.cleanup(probe);
                    steps++;
                    int pred = Integer.parseInt(m.name().substring(1));
                    if (pred == chain[i + 1]) correct++;
                    cur = pred; // follow the (possibly wrong) recalled successor
                }
            }
            System.out.printf("   %12d | %5.1f%%%n", L, 100.0 * correct / steps);
        }
        System.out.println();
        System.out.println("   (one vector storing a whole sequence; replay errors compound. The length where");
        System.out.println("    replay stays high is how long a sequence VSA can hold-and-walk holographically.)");
    }
}
