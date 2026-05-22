package com.geomind.hdc;

import java.util.random.RandomGenerator;
import java.util.random.RandomGeneratorFactory;

/**
 * A <b>Resonator Network</b> (Frady, Kent, Olshausen &amp; Sommer, 2020): the decomposition organ.
 *
 * <p>Binding ({@link Hypervector#bind XOR}) is reversible only if you already know all but one
 * factor. But a hypervector that is the product of several unknown atoms &mdash;
 * {@code p = a &oplus; b &oplus; c} where each of {@code a,b,c} is some entry of a known codebook
 * &mdash; hides a combinatorial search: trying every {@code (a,b,c)} triple is hopeless when each
 * codebook has thousands of entries. The resonator solves it without enumerating: it holds a
 * <i>superposition</i> guess for every factor at once and lets them clean each other up by
 * resonance, converging on the one combination that is mutually consistent.</p>
 *
 * <h2>Mechanics (pure integer / bitwise)</h2>
 * Work in <b>bipolar</b> form, mapping each bit {@code b -> (b ? -1 : +1)}. Under this map XOR
 * becomes elementwise multiplication, so unbinding is just multiplying. For each factor {@code f},
 * one resonator step is:
 * <ol>
 *   <li><b>unbind</b> the others: {@code u_f = p * PROD_{g != f} x_g}  (estimate of factor f);</li>
 *   <li><b>project</b> onto its codebook: similarity {@code a_k = <u_f, codeword_k>};</li>
 *   <li><b>clean up</b> by reconstruction: {@code x_f := sign( SUM_k a_k * codeword_k )}.</li>
 * </ol>
 * All factors update together each iteration; the loop runs until the estimates stop changing (a
 * fixed point) or a cap is hit. Read out each factor as the codebook entry it most resembles.
 */
public final class ResonatorNetwork {

    private final int dimension;
    private final int numFactors;
    /** Codebooks in bipolar form: {@code book[factor][candidate][bit] in {+1,-1}}. */
    private final byte[][][] book;
    private final int maxIterations;
    private final int maxRestarts;
    private final RandomGenerator rng;

    /**
     * Outcome of a factorization: the chosen codebook index per factor, the total iterations spent
     * (summed across restarts), and whether the answer was <i>verified</i> &mdash; i.e. re-binding
     * the recovered atoms reproduces the input product exactly. An unverified result is the
     * resonator's best guess but not a proven factorization.
     */
    public record Result(int[] factorIndices, int iterations, boolean verified) { }

    /**
     * @param codebooks     one codebook per factor; {@code codebooks[f]} are the candidate atoms
     *                      for factor {@code f} (all the same dimension)
     * @param maxIterations safety cap on resonator iterations per attempt
     * @param maxRestarts   how many random-restart attempts before giving up (the resonator can
     *                      verify its own answer, so restarts are cheap insurance against limit
     *                      cycles); the first attempt starts from the codebook superposition
     * @param seed          RNG seed for the random restarts (reproducible)
     */
    public ResonatorNetwork(Hypervector[][] codebooks, int maxIterations, int maxRestarts, long seed) {
        if (codebooks.length == 0) throw new IllegalArgumentException("need >= 1 factor");
        this.numFactors = codebooks.length;
        this.dimension = codebooks[0][0].dimension();
        this.maxIterations = maxIterations;
        this.maxRestarts = Math.max(1, maxRestarts);
        this.rng = RandomGeneratorFactory.of("L64X128MixRandom").create(seed);
        this.book = new byte[numFactors][][];
        for (int f = 0; f < numFactors; f++) {
            book[f] = new byte[codebooks[f].length][];
            for (int k = 0; k < codebooks[f].length; k++) {
                book[f][k] = bipolar(codebooks[f][k]);
            }
        }
    }

    /** Factor a composite product back into one codebook entry per factor. */
    public Result factor(Hypervector composite) {
        byte[] p = bipolar(composite);
        int totalIters = 0;
        int[] best = null;
        int bestMismatch = Integer.MAX_VALUE;

        for (int attempt = 0; attempt < maxRestarts; attempt++) {
            byte[][] x = (attempt == 0) ? initFromMean() : initRandom();
            int iter = 0;
            while (iter < maxIterations) {
                iter++;
                boolean changed = false;
                // Asynchronous (Gauss-Seidel) sweep: each factor unbinds against its neighbours'
                // most recent estimates, which converges far more reliably than a synchronous swap.
                for (int f = 0; f < numFactors; f++) {
                    int[] u = new int[dimension];
                    for (int i = 0; i < dimension; i++) {
                        int prod = p[i];
                        for (int g = 0; g < numFactors; g++) if (g != f) prod *= x[g][i];
                        u[i] = prod;
                    }
                    byte[] cleaned = cleanup(f, u);
                    for (int i = 0; i < dimension; i++)
                        if (cleaned[i] != x[f][i]) { changed = true; }
                    x[f] = cleaned;
                }
                if (!changed) break; // reached a fixed point
            }
            totalIters += iter;

            int[] idx = new int[numFactors];
            for (int f = 0; f < numFactors; f++) idx[f] = bestMatch(f, x[f]);

            int mismatch = reconstructionMismatch(p, idx);
            if (mismatch < bestMismatch) { bestMismatch = mismatch; best = idx; }
            if (mismatch == 0) return new Result(idx, totalIters, true); // verified exact answer
        }
        return new Result(best, totalIters, false);
    }

    // ----- internals -------------------------------------------------------------------------

    /** Project u onto codebook f (dot products), reconstruct, and threshold back to bipolar. */
    private byte[] cleanup(int f, int[] u) {
        byte[][] cb = book[f];
        int k = cb.length;
        long[] a = new long[k];
        for (int c = 0; c < k; c++) {
            long dot = 0;
            byte[] code = cb[c];
            for (int i = 0; i < dimension; i++) dot += (long) u[i] * code[i];
            a[c] = dot;
        }
        byte[] out = new byte[dimension];
        for (int i = 0; i < dimension; i++) {
            long acc = 0;
            for (int c = 0; c < k; c++) acc += a[c] * cb[c][i];
            out[i] = (byte) (acc >= 0 ? 1 : -1);
        }
        return out;
    }

    private int bestMatch(int f, byte[] estimate) {
        byte[][] cb = book[f];
        int best = 0; long bestDot = Long.MIN_VALUE;
        for (int c = 0; c < cb.length; c++) {
            long dot = 0;
            byte[] code = cb[c];
            for (int i = 0; i < dimension; i++) dot += (long) estimate[i] * code[i];
            if (dot > bestDot) { bestDot = dot; best = c; }
        }
        return best;
    }

    /** First attempt: every factor starts at the sign of its codebook's superposition. */
    private byte[][] initFromMean() {
        byte[][] x = new byte[numFactors][dimension];
        for (int f = 0; f < numFactors; f++) {
            byte[][] cb = book[f];
            for (int i = 0; i < dimension; i++) {
                int sum = 0;
                for (byte[] code : cb) sum += code[i];
                x[f][i] = (byte) (sum >= 0 ? 1 : -1);
            }
        }
        return x;
    }

    /** Restart attempts: random bipolar estimates, to break out of limit cycles. */
    private byte[][] initRandom() {
        byte[][] x = new byte[numFactors][dimension];
        for (int f = 0; f < numFactors; f++)
            for (int i = 0; i < dimension; i++)
                x[f][i] = (byte) (rng.nextBoolean() ? 1 : -1);
        return x;
    }

    /**
     * Self-check: re-bind the chosen atoms and count bit mismatches against the input product.
     * Zero means a proven-correct factorization (binding is exact and reversible).
     */
    private int reconstructionMismatch(byte[] p, int[] idx) {
        int mismatch = 0;
        for (int i = 0; i < dimension; i++) {
            int prod = 1;
            for (int f = 0; f < numFactors; f++) prod *= book[f][idx[f]][i];
            if (prod != p[i]) mismatch++;
        }
        return mismatch;
    }

    /** Map a binary hypervector to bipolar: bit 0 -> +1, bit 1 -> -1 (so XOR becomes multiply). */
    private byte[] bipolar(Hypervector v) {
        byte[] b = new byte[dimension];
        for (int i = 0; i < dimension; i++) b[i] = (byte) (v.getBit(i) ? -1 : 1);
        return b;
    }
}
