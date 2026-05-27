package com.geomind.hdc;

import java.util.ArrayList;
import java.util.List;
import java.util.random.RandomGenerator;
import java.util.random.RandomGeneratorFactory;

/**
 * Frontier idea -- VSA dependency-arc binding (the literal VSA-native grammar). A sentence's structure
 * is a set of (relation-role, filler-word) arcs; the whole structure is one hypervector =
 * {@code bundle( role_i ⊕ filler_i )}. "Parsing" is unbinding: {@code structure ⊕ role} cleans up to
 * that role's filler. Pure bind/bundle/cleanup -- the existing ops.
 *
 * <p>The honest, bounded test (the only one that matters first): CAPACITY. How many role&rarr;filler
 * arcs can a single 10,240-bit vector hold before recovery breaks? That decides whether a VSA grammar
 * can represent real sentence structure at all. Sweep arc-count, measure exact recovery vs a cleanup
 * dictionary, compared to chance.</p>
 */
public final class DependencyDemo {

    public static void main(String[] args) {
        int dim = Hyperspace.DEFAULT_DIMENSION;
        long seed = 20260526L;
        Hyperspace space = new Hyperspace(dim, seed);
        RandomGenerator rng = RandomGeneratorFactory.of("L64X128MixRandom").create(seed);

        int ROLES = 14;                 // distinct relation roles (nsubj, dobj, amod, ...)
        int VOCAB = 1000;               // cleanup dictionary size (chance = 1/VOCAB)
        Hypervector[] role = new Hypervector[ROLES];
        for (int i = 0; i < ROLES; i++) role[i] = space.atom();
        ItemMemory words = new ItemMemory();
        Hypervector[] wv = new Hypervector[VOCAB];
        for (int i = 0; i < VOCAB; i++) { wv[i] = space.atom(); words.put("w" + i, wv[i]); }

        System.out.println("==================================================");
        System.out.println(" VSA DEPENDENCY-ARC BINDING -- structure capacity");
        System.out.printf ("   dim=%,d, roles=%d, cleanup dict=%,d (chance %.2f%%)%n", dim, ROLES, VOCAB, 100.0 / VOCAB);
        System.out.println("==================================================");
        System.out.println("   arcs/sentence | exact role->filler recovery");

        int trials = 300;
        for (int L : new int[]{2, 3, 4, 5, 6, 8, 10, 12, 14}) {
            int correct = 0, totalArcs = 0;
            for (int t = 0; t < trials; t++) {
                // build a random structure of L arcs (distinct roles, random fillers)
                int[] usedRole = new int[L]; int[] usedWord = new int[L];
                List<Hypervector> arcs = new ArrayList<>();
                boolean[] taken = new boolean[ROLES];
                for (int a = 0; a < L; a++) {
                    int r; do { r = rng.nextInt(ROLES); } while (taken[r]); taken[r] = true;
                    int w = rng.nextInt(VOCAB);
                    usedRole[a] = r; usedWord[a] = w;
                    arcs.add(role[r].bind(wv[w]));
                }
                Hypervector structure = Hypervector.bundle(arcs.toArray(new Hypervector[0]));
                // parse: recover each role's filler by unbinding
                for (int a = 0; a < L; a++) {
                    Hypervector probe = structure.bind(role[usedRole[a]]);
                    ItemMemory.Match m = words.cleanup(probe);
                    totalArcs++;
                    if (m.name().equals("w" + usedWord[a])) correct++;
                }
            }
            System.out.printf("   %8d arcs  | %6.1f%%%n", L, 100.0 * correct / totalArcs);
        }
        System.out.println();
        System.out.println("   (recovery falls as arcs are crammed into one vector -- the bundle capacity wall.");
        System.out.println("    the clean-recovery ceiling tells us how deep a syntactic structure VSA can hold.)");
    }
}
