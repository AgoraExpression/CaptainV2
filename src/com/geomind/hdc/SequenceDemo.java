package com.geomind.hdc;

import java.util.random.RandomGenerator;
import java.util.random.RandomGeneratorFactory;

/**
 * Proves the {@link SequenceWindow} organ: order is encoded geometrically, and a 3-word window is
 * recovered cleanly even against a huge vocabulary &mdash; the scalable, joint-search-free way.
 *
 * <ol>
 *   <li><b>Arrow of time</b> &mdash; {@code window(A,B,C)} vs reorderings: shows order changes the
 *       geometry (quasi-orthogonal), so sequence lives inside one static vector.</li>
 *   <li><b>Vast-vocabulary recovery</b> &mdash; build a large Lexicon, encode random 3-word
 *       windows, recover all three slots by de-permute + cleanup, and report exact-recovery rate
 *       and recovery similarity. Stays ~100% at tens of thousands of words because each slot is
 *       recovered independently, not by joint factorization.</li>
 * </ol>
 */
public final class SequenceDemo {

    public static void main(String[] args) {
        long seed = 20260520L;
        Hyperspace space = new Hyperspace(Hyperspace.DEFAULT_DIMENSION, seed);
        Lexicon lex = new Lexicon(space);

        System.out.println("==================================================");
        System.out.println(" SEQUENCE WINDOW  -- the arrow of time (permutation rho)");
        System.out.printf ("   dim=%,d, window=3 words, pure integer/bitwise%n", space.dimension());
        System.out.println("==================================================");

        orderTest(lex);
        recoveryTest(space, seed);

        System.out.println();
        System.out.println("Order is a spatial coordinate now: rho stamps position into the same");
        System.out.println("geometry as meaning, and any slot reads back with one de-permute + cleanup.");
        System.out.println("This is the 'thick now' the sequence learner will carve into the crystal.");
    }

    /** Show that reordering the same words yields a quasi-orthogonal (distinct) window. */
    private static void orderTest(Lexicon lex) {
        System.out.println();
        System.out.println("1. ARROW OF TIME  (same words, different order -> different vector)");
        System.out.println("--------------------------------------------------");

        Hypervector abc = SequenceWindow.encode(lex, "the", "cat", "sat");
        Hypervector cba = SequenceWindow.encode(lex, "sat", "cat", "the");
        Hypervector bca = SequenceWindow.encode(lex, "cat", "sat", "the");
        Hypervector abc2 = SequenceWindow.encode(lex, "the", "cat", "sat");

        System.out.printf("   'the cat sat'  vs  itself        : %.3f  (identical)%n", abc.similarity(abc2));
        System.out.printf("   'the cat sat'  vs  'sat cat the'  : %.3f  (reversed -> distinct)%n", abc.similarity(cba));
        System.out.printf("   'the cat sat'  vs  'cat sat the'  : %.3f  (rotated  -> distinct)%n", abc.similarity(bca));

        // round-trip: recover each slot of 'the cat sat'
        String[] truth = {"the", "cat", "sat"};
        System.out.print("   round-trip recover 'the cat sat' :");
        for (int j = 0; j < 3; j++) System.out.print(" " + SequenceWindow.recover(lex, abc, j).name());
        System.out.println();
    }

    /** Encode/recover random windows over a large vocabulary; report accuracy and similarity. */
    private static void recoveryTest(Hyperspace space, long seed) {
        System.out.println();
        System.out.println("2. VAST-VOCABULARY RECOVERY  (recover 3-word windows by de-permute + cleanup)");
        System.out.println("--------------------------------------------------");
        System.out.println("   vocabulary | windows | slot recovery | avg similarity");

        RandomGenerator rng = RandomGeneratorFactory.of("L64X128MixRandom").create(seed ^ 0x5E0);
        int[] vocabSizes = {500, 5000, 20000};
        int windows = 200;

        for (int vocab : vocabSizes) {
            // a fresh space so atoms are independent per vocabulary size
            Lexicon lex = new Lexicon(new Hyperspace(space.dimension(), seed));
            for (int i = 0; i < vocab; i++) lex.encode("w" + i);

            int slots = 0, correct = 0;
            double simSum = 0;
            for (int t = 0; t < windows; t++) {
                String a = "w" + rng.nextInt(vocab);
                String b = "w" + rng.nextInt(vocab);
                String c = "w" + rng.nextInt(vocab);
                String[] truth = {a, b, c};
                Hypervector window = SequenceWindow.encode(lex, a, b, c);
                for (int j = 0; j < 3; j++) {
                    ItemMemory.Match m = SequenceWindow.recover(lex, window, j);
                    slots++;
                    if (m.name().equals(truth[j])) correct++;
                    simSum += m.similarity();
                }
            }
            System.out.printf("   %,9d | %,7d |   %5.1f%%      |   %.3f%n",
                    vocab, windows, 100.0 * correct / slots, simSum / slots);
        }
        System.out.println("   (each slot recovered independently -- no joint search, so vocab size barely matters)");
    }
}
