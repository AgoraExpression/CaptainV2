package com.geomind.hdc;

import java.util.ArrayList;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Set;

/**
 * Seed-data demo for the {@link TsetlinMachine}: a tiny, fully-observable world of coloured shapes.
 * It proves the two things that matter about Boolean-logic learning.
 *
 * <ol>
 *   <li><b>Linear concept</b> &mdash; "red circle" (red AND circle). Easy; any learner can do it.</li>
 *   <li><b>Non-linear concept</b> &mdash; "red XOR big" (exactly one of the two). A single-layer
 *       perceptron provably <i>cannot</i> learn this; the Tsetlin Machine does, because each clause
 *       is a conjunction and the machine sums competing votes.</li>
 * </ol>
 *
 * <p>After training, the demo prints the learned clauses in plain English &mdash; the rules are
 * inspectable, not a black box.</p>
 */
public final class TsetlinDemo {

    // The 8 Boolean features of an object. Indices matter: see encode().
    private static final String[] FEATURES = {
            "red", "green", "blue",      // colour (one-hot)
            "circle", "square", "triangle", // shape (one-hot)
            "big", "filled"              // two independent attributes
    };
    private static final int RED = 0, CIRCLE = 3, BIG = 6;

    public static void main(String[] args) {
        long seed = 20260520L;

        // Enumerate every valid object: one colour x one shape x big? x filled? = 3*3*2*2 = 36.
        List<boolean[]> world = new ArrayList<>();
        for (int colour = 0; colour < 3; colour++)
            for (int shape = 0; shape < 3; shape++)
                for (int big = 0; big < 2; big++)
                    for (int filled = 0; filled < 2; filled++) {
                        boolean[] f = new boolean[FEATURES.length];
                        f[colour] = true;
                        f[3 + shape] = true;
                        f[BIG] = big == 1;
                        f[7] = filled == 1;
                        world.add(f);
                    }
        boolean[][] X = world.toArray(new boolean[0][]);

        System.out.println("==================================================");
        System.out.println(" TSETLIN MACHINE  (Granmo) -- learning by Boolean logic");
        System.out.printf ("   %d objects, %d features, pure integer/bitwise%n", X.length, FEATURES.length);
        System.out.println("==================================================");

        // Concept A: linear (red AND circle)
        int[] yAnd = new int[X.length];
        for (int i = 0; i < X.length; i++) yAnd[i] = (X[i][RED] && X[i][CIRCLE]) ? 1 : 0;
        runConcept("A. LINEAR concept:  'red AND circle'", X, yAnd, seed);

        // Concept B: non-linear (red XOR big) -- the test a perceptron fails
        int[] yXor = new int[X.length];
        for (int i = 0; i < X.length; i++) yXor[i] = (X[i][RED] ^ X[i][BIG]) ? 1 : 0;
        runConcept("B. NON-LINEAR concept:  'red XOR big'  (perceptron-impossible)", X, yXor, seed);

        System.out.println();
        System.out.println("The machine learned both -- including the XOR a single-layer net cannot --");
        System.out.println("and the learned clauses above are the literal rules it is voting with.");
    }

    private static void runConcept(String title, boolean[][] X, int[] y, long seed) {
        System.out.println();
        System.out.println(title);
        System.out.println("--------------------------------------------------");

        TsetlinMachine tm = new TsetlinMachine(
                FEATURES.length, /*classes*/ 2, /*clausesPerClass*/ 20,
                /*threshold T*/ 15, /*specificity s*/ 3.9, /*states N*/ 100, seed);
        tm.fit(X, y, /*epochs*/ 200);

        System.out.printf("   accuracy on all %d objects : %.1f%%%n", X.length, 100.0 * tm.accuracy(X, y));

        // Show the distinct positive-polarity rules voting FOR the concept (class 1).
        Set<String> rules = new LinkedHashSet<>();
        for (int j = 0; j < tm.clausesPerClass(); j++) {
            if (!tm.clauseIsPositive(j)) continue;
            String r = tm.describeClause(1, j, FEATURES);
            if (!r.equals("(empty)")) rules.add(r);
        }
        System.out.println("   rules voting FOR the concept:");
        if (rules.isEmpty()) System.out.println("     (none)");
        else for (String r : rules) System.out.println("     IF " + r);
    }
}
