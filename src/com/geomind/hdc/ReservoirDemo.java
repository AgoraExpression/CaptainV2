package com.geomind.hdc;

import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * Organ 3/6 -- Reservoir computing (Maass/Jaeger), VSA-native. A fixed (untrained) recurrent reservoir
 * carries a fading memory of the token stream: {@code S_t = majority-bundle( ρ(S_{t-1}), id[token_t] )}.
 * Permutation shifts the running state each step, so older tokens are rotated further and decorrelate
 * (fade) -- an echo state in pure bits, no weights, no backprop. The only "trained" part is a cheap
 * nearest-prototype readout: bundle the reservoir states that precede each region, then predict the
 * next region by similarity. Classic reservoir setup (fixed dynamics + linear readout).
 *
 * <p>Honest test: does the reservoir's longer memory beat the order-1 region bigram at predicting the
 * next region on held-out text? If yes, time/sequence is genuinely captured and the organ earns its
 * place; if not, drop it.</p>
 */
public final class ReservoirDemo {

    public static void main(String[] args) throws Exception {
        Path corpus = Path.of(args.length >= 1 ? args[0] : "corpus/library.txt");
        List<String> tokens = Tokenizer.tokenize(Files.readString(corpus, StandardCharsets.UTF_8));
        int dim = Hyperspace.DEFAULT_DIMENSION;
        Hyperspace space = new Hyperspace(dim, 20260526L);

        SemanticMemory sm = new SemanticMemory(2048, 20260521L, 2);
        sm.train(tokens, 8);
        SemanticReactor reactor = new SemanticReactor(sm);
        reactor.build(tokens, 0.58);
        int K = reactor.regionCount(), OOV = K, C = K + 1;

        int[] reg = new int[tokens.size()];
        for (int i = 0; i < tokens.size(); i++) { int r = reactor.regionOf(tokens.get(i)); reg[i] = r < 0 ? OOV : r; }

        Map<String, Hypervector> id = new HashMap<>();
        java.util.function.Function<String, Hypervector> atom = w -> id.computeIfAbsent(w, k -> space.atom());

        int split = (int) (tokens.size() * 0.9);

        // readout: tally of reservoir states that PRECEDE a token of each region (trained on first 90%)
        int[][] readoutTally = new int[C][];
        Hypervector[] readout = new Hypervector[C];
        // baselines
        int[] uni = new int[C]; int[][] bi = new int[C][];

        int[] mem = new int[dim];        // leaky reservoir potentials (fading memory)
        boolean finalized = false;
        int total = 0, resHit = 0, biHit = 0, baseHit = 0, majority = 0;

        for (int i = 0; i < tokens.size(); i++) {
            Hypervector s = signOf(mem, dim);   // state summarizing tokens [0..i-1]
            // state s summarizes tokens [0..i-1]; we use it to predict region of token i
            if (i >= 1) {
                int truth = reg[i];
                if (i < split) {
                    // TRAIN: accumulate readout + baselines
                    uni[truth]++;
                    if (bi[reg[i - 1]] == null) bi[reg[i - 1]] = new int[C];
                    bi[reg[i - 1]][truth]++;
                    if (readoutTally[truth] == null) readoutTally[truth] = new int[dim];
                    int[] t = readoutTally[truth];
                    for (int b = 0; b < dim; b++) t[b] += s.getBit(b) ? 1 : -1;
                } else {
                    if (!finalized) {
                        majority = argmax(uni);
                        for (int r = 0; r < C; r++) readout[r] = readoutTally[r] == null ? null : signOf(readoutTally[r], dim);
                        finalized = true;
                    }
                    // TEST (OOV-free): only score real-region truths
                    if (truth != OOV) {
                        total++;
                        if (truth == majority) baseHit++;
                        int[] bd = bi[reg[i - 1]];
                        if ((bd == null ? majority : argmax(bd)) == truth) biHit++;
                        // reservoir readout: nearest readout prototype to current state
                        int pred = 0; double best = Double.NEGATIVE_INFINITY;
                        for (int r = 0; r < C; r++) {
                            if (readout[r] == null) continue;
                            double sim = s.similarity(readout[r]);
                            if (sim > best) { best = sim; pred = r; }
                        }
                        if (pred == truth) resHit++;
                    }
                }
            }
            // update reservoir with token i: rotate the memory by 1 (arrow of time), decay it ~25%,
            // then inject the new token. A genuine leaky echo-state in integers -- recent tokens weigh
            // most, older ones rotate away and fade. (Not a degenerate 2-way bundle.)
            Hypervector tok = atom.apply(tokens.get(i));
            int[] nm = new int[dim];
            for (int b = 0; b < dim; b++) { int v = mem[b]; nm[(b + 1) % dim] = v - (v >> 2); }
            for (int b = 0; b < dim; b++) nm[b] += tok.getBit(b) ? 4 : -4;
            mem = nm;
        }

        System.out.println("==================================================");
        System.out.println(" ORGAN 3/6 RESERVOIR -- held-out next-region prediction");
        System.out.printf ("   corpus: %s%n   %,d tokens, %d regions, %,d held-out preds%n", corpus, tokens.size(), K, total);
        System.out.println("==================================================");
        System.out.printf("   majority baseline:   top-1 %5.1f%%%n", pct(baseHit, total));
        System.out.printf("   region bigram:       top-1 %5.1f%%%n", pct(biHit, total));
        System.out.printf("   RESERVOIR readout:   top-1 %5.1f%%%n", pct(resHit, total));
        double lift = pct(resHit, total) - pct(biHit, total);
        System.out.printf("%n   reservoir vs bigram: %+.1f points -> %s%n", lift,
                lift >= 2 ? "REAL sequence memory (worth wiring in)" : lift > 0 ? "marginal" : "no gain (drop it)");
    }

    private static Hypervector signOf(int[] t, int dim) {
        long[] w = new long[dim / 64];
        for (int i = 0; i < t.length; i++) if (t[i] >= 0) w[i >>> 6] |= (1L << (i & 63));
        return Hypervector.of(dim, w);
    }
    private static int argmax(int[] a) { int b = 0; for (int i = 1; i < a.length; i++) if (a[i] > a[b]) b = i; return b; }
    private static double pct(int n, int d) { return d == 0 ? 0 : 100.0 * n / d; }
}
