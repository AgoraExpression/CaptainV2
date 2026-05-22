package com.geomind.hdc;

import java.util.random.RandomGenerator;
import java.util.random.RandomGeneratorFactory;

/**
 * A multi-class <b>Tsetlin Machine</b> (Granmo, 2018): learning by Boolean logic instead of
 * gradients. It is the natural learning organ for a bit-vector mind &mdash; everything here is
 * integer and bitwise, no floats in the model itself, no GPU.
 *
 * <h2>How it works</h2>
 * The input is a vector of {@code o} Boolean <i>features</i>. Each feature contributes two
 * <i>literals</i>: itself and its negation, so there are {@code 2o} literals. A <i>clause</i> is a
 * conjunction (logical AND) over a chosen subset of literals; which literals are in is decided by a
 * tiny {@link <i>Tsetlin automaton</i>} per (clause, literal) &mdash; a counter with {@code 2N}
 * states whose upper half means "include this literal." A clause outputs 1 only if every included
 * literal is true.
 *
 * <p>Each class owns a pool of clauses, half with <b>positive</b> polarity (evidence <i>for</i> the
 * class) and half <b>negative</b> (evidence <i>against</i>). The class score is
 * {@code sum(positive clauses that fired) - sum(negative clauses that fired)}; prediction is the
 * highest-scoring class. Learning nudges the automata with two feedback rules:</p>
 * <ul>
 *   <li><b>Type I</b> &mdash; combats false negatives: reinforces literals that agree with a firing
 *       clause (specificity {@code s}) and randomly forgets to stay general.</li>
 *   <li><b>Type II</b> &mdash; combats false positives: includes a currently-false literal to break
 *       a clause that fired when it should not have.</li>
 * </ul>
 *
 * <p>Because clauses are conjunctions and the machine sums competing votes, it learns genuinely
 * non-linear concepts (XOR and friends) that a single-layer perceptron cannot &mdash; and the
 * learned rules are human-readable, not a black box.</p>
 */
public final class TsetlinMachine {

    private final int numFeatures;     // o
    private final int numLiterals;     // 2o  (feature 0..o-1, then their negations)
    private final int numClasses;
    private final int clausesPerClass; // even: alternating +,-,+,- ... by index parity
    private final int threshold;       // T  (votes are clamped to [-T, T] for resource allocation)
    private final double s;            // specificity; higher s => more specific (sparser) clauses
    private final int numStates;       // N; automaton state in [1, 2N], "include" iff state > N

    /** Automaton states: {@code state[class][clause][literal]}, each in {@code [1, 2N]}. */
    private final short[][][] state;

    private final RandomGenerator rng;

    public TsetlinMachine(int numFeatures, int numClasses, int clausesPerClass,
                          int threshold, double s, int numStates, long seed) {
        if (numClasses < 2) throw new IllegalArgumentException("need >= 2 classes");
        if ((clausesPerClass & 1) != 0) throw new IllegalArgumentException("clausesPerClass must be even");
        this.numFeatures = numFeatures;
        this.numLiterals = 2 * numFeatures;
        this.numClasses = numClasses;
        this.clausesPerClass = clausesPerClass;
        this.threshold = threshold;
        this.s = s;
        this.numStates = numStates;
        this.rng = RandomGeneratorFactory.of("L64X128MixRandom").create(seed);

        this.state = new short[numClasses][clausesPerClass][numLiterals];
        // Initialise every automaton at the include/exclude boundary (N or N+1), so clauses start
        // near-empty and grow only the literals the data justifies.
        for (int c = 0; c < numClasses; c++)
            for (int j = 0; j < clausesPerClass; j++)
                for (int k = 0; k < numLiterals; k++)
                    state[c][j][k] = (short) (rng.nextBoolean() ? numStates : numStates + 1);
    }

    // ----- inference -------------------------------------------------------------------------

    /** Predict the class of one example. */
    public int predict(boolean[] features) {
        boolean[] lit = literals(features);
        int best = 0;
        int bestScore = Integer.MIN_VALUE;
        for (int c = 0; c < numClasses; c++) {
            int score = classSum(c, lit, true);
            if (score > bestScore) { bestScore = score; best = c; }
        }
        return best;
    }

    public double accuracy(boolean[][] X, int[] y) {
        int correct = 0;
        for (int i = 0; i < X.length; i++) if (predict(X[i]) == y[i]) correct++;
        return (double) correct / X.length;
    }

    // ----- training --------------------------------------------------------------------------

    /** Train for a number of epochs, shuffling the order each time. */
    public void fit(boolean[][] X, int[] y, int epochs) {
        int[] order = new int[X.length];
        for (int i = 0; i < order.length; i++) order[i] = i;
        for (int e = 0; e < epochs; e++) {
            shuffle(order);
            for (int idx : order) update(X[idx], y[idx]);
        }
    }

    /** One learning step on a single (features, class) example. */
    public void update(boolean[] features, int target) {
        boolean[] lit = literals(features);

        // (1) Reinforce the TARGET class. Positive clauses get Type I (recognise the pattern),
        //     negative clauses get Type II (stop voting against it).
        int sumT = clamp(classSum(target, lit, false));
        double pTarget = (threshold - sumT) / (2.0 * threshold);
        for (int j = 0; j < clausesPerClass; j++) {
            if (rng.nextDouble() > pTarget) continue;
            if (isPositive(j)) typeI(target, j, lit); else typeII(target, j, lit);
        }

        // (2) Suppress one randomly chosen RIVAL class (the contrast that makes a vote meaningful).
        int rival = rng.nextInt(numClasses - 1);
        if (rival >= target) rival++;
        int sumR = clamp(classSum(rival, lit, false));
        double pRival = (threshold + sumR) / (2.0 * threshold);
        for (int j = 0; j < clausesPerClass; j++) {
            if (rng.nextDouble() > pRival) continue;
            if (isPositive(j)) typeII(rival, j, lit); else typeI(rival, j, lit);
        }
    }

    /** Type I feedback: pull the clause toward recognising this (firing) example. */
    private void typeI(int c, int j, boolean[] lit) {
        short[] ta = state[c][j];
        int out = clauseOutput(c, j, lit, false);
        for (int k = 0; k < numLiterals; k++) {
            if (out == 1 && lit[k]) {
                // literal agrees with a firing clause -> include it (strong, prob (s-1)/s)
                if (rng.nextDouble() <= (s - 1.0) / s) inc(ta, k);
            } else {
                // clause didn't fire, or literal is false -> forget toward exclude (prob 1/s)
                if (rng.nextDouble() <= 1.0 / s) dec(ta, k);
            }
        }
    }

    /** Type II feedback: break a clause that fired but shouldn't have, by including a false literal. */
    private void typeII(int c, int j, boolean[] lit) {
        if (clauseOutput(c, j, lit, false) == 0) return; // only acts on firing clauses
        short[] ta = state[c][j];
        for (int k = 0; k < numLiterals; k++) {
            boolean included = ta[k] > numStates;
            if (!lit[k] && !included) inc(ta, k); // deterministic: makes the AND go false
        }
    }

    // ----- clause / vote mechanics -----------------------------------------------------------

    /**
     * Output of one clause: 1 iff every included literal is true. An all-exclude (empty) clause
     * outputs 1 during training (so it can start learning) but 0 at inference (it abstains).
     */
    private int clauseOutput(int c, int j, boolean[] lit, boolean predict) {
        short[] ta = state[c][j];
        boolean empty = true;
        for (int k = 0; k < numLiterals; k++) {
            if (ta[k] > numStates) {           // literal is included
                empty = false;
                if (!lit[k]) return 0;          // included literal is false -> clause is false
            }
        }
        return (empty && predict) ? 0 : 1;
    }

    private int classSum(int c, boolean[] lit, boolean predict) {
        int sum = 0;
        for (int j = 0; j < clausesPerClass; j++) {
            if (clauseOutput(c, j, lit, predict) == 1) sum += isPositive(j) ? 1 : -1;
        }
        return sum;
    }

    private boolean isPositive(int clauseIdx) { return (clauseIdx & 1) == 0; }

    private int clamp(int v) { return Math.max(-threshold, Math.min(threshold, v)); }

    private void inc(short[] ta, int k) { if (ta[k] < 2 * numStates) ta[k]++; }
    private void dec(short[] ta, int k) { if (ta[k] > 1) ta[k]--; }

    /** Build the literal vector: features, then their negations. */
    private boolean[] literals(boolean[] features) {
        boolean[] lit = new boolean[numLiterals];
        for (int i = 0; i < numFeatures; i++) {
            lit[i] = features[i];
            lit[numFeatures + i] = !features[i];
        }
        return lit;
    }

    private void shuffle(int[] a) {
        for (int i = a.length - 1; i > 0; i--) {
            int j = rng.nextInt(i + 1);
            int t = a[i]; a[i] = a[j]; a[j] = t;
        }
    }

    // ----- interpretability ------------------------------------------------------------------

    /**
     * Render a clause as the human-readable conjunction of its included literals, e.g.
     * {@code "red AND NOT big"}. {@code featureNames.length} must equal {@code numFeatures}.
     */
    public String describeClause(int c, int j, String[] featureNames) {
        StringBuilder sb = new StringBuilder();
        short[] ta = state[c][j];
        for (int k = 0; k < numLiterals; k++) {
            if (ta[k] > numStates) {
                if (sb.length() > 0) sb.append(" AND ");
                if (k < numFeatures) sb.append(featureNames[k]);
                else sb.append("NOT ").append(featureNames[k - numFeatures]);
            }
        }
        return sb.length() == 0 ? "(empty)" : sb.toString();
    }

    public int numClasses()      { return numClasses; }
    public int clausesPerClass() { return clausesPerClass; }
    public boolean clauseIsPositive(int j) { return isPositive(j); }
}
