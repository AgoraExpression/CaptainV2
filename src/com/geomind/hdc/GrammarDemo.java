package com.geomind.hdc;

import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * Grammar organ, step 1: is there higher-order syntactic structure in the region (word-class) stream
 * that the current order-1 transition model misses? We learn region n-grams over the corpus's
 * token-&gt;region sequence and test, on HELD-OUT text, whether predicting the next region from the
 * previous TWO regions (order-2, a syntactic skeleton) beats the previous ONE (order-1) and the
 * majority baseline. A real gap = real structure to exploit; no gap = honestly drop it.
 *
 * <p>Pure integer: regions are the property clusters Captain already learns; this just counts class
 * transitions and predicts by argmax, with order-2 backing off to order-1 on unseen contexts.</p>
 */
public final class GrammarDemo {

    public static void main(String[] args) throws Exception {
        Path corpus = Path.of(args.length >= 1 ? args[0] : "corpus/library.txt");
        List<String> tokens = Tokenizer.tokenize(Files.readString(corpus, StandardCharsets.UTF_8));
        SemanticMemory sm = new SemanticMemory(2048, 20260521L, 2);
        sm.train(tokens, 8);
        SemanticReactor r = new SemanticReactor(sm);
        r.build(tokens, 0.58);

        int K = r.regionCount();
        int OOV = K;            // rare/unknown words get their own class
        int C = K + 1;

        int[] seq = new int[tokens.size()];
        for (int i = 0; i < tokens.size(); i++) {
            int reg = r.regionOf(tokens.get(i));
            seq[i] = reg < 0 ? OOV : reg;
        }

        int split = (int) (seq.length * 0.9);   // train on first 90%, test on last 10% (held-out)

        int[] uni = new int[C];
        int[][] bi = new int[C][];
        Map<Long, int[]> tri = new HashMap<>();
        for (int i = 0; i < split; i++) {
            uni[seq[i]]++;
            if (i >= 1) {
                if (bi[seq[i - 1]] == null) bi[seq[i - 1]] = new int[C];
                bi[seq[i - 1]][seq[i]]++;
            }
            if (i >= 2) {
                long key = (long) seq[i - 2] * C + seq[i - 1];
                tri.computeIfAbsent(key, k -> new int[C])[seq[i]]++;
            }
        }
        int majority = argmax(uni);

        int total = 0, baseHit = 0, biHit = 0, triHit = 0, biTop3 = 0, triTop3 = 0, triBacked = 0;
        for (int i = split + 2; i < seq.length; i++) {
            int truth = seq[i];
            total++;
            if (truth == majority) baseHit++;

            int[] bd = bi[seq[i - 1]];
            int biPred = (bd == null) ? majority : argmax(bd);
            if (biPred == truth) biHit++;
            if (bd != null && inTop(bd, truth, 3)) biTop3++;

            long key = (long) seq[i - 2] * C + seq[i - 1];
            int[] td = tri.get(key);
            int triPred;
            if (td != null) triPred = argmax(td);
            else { triPred = (bd == null) ? majority : argmax(bd); triBacked++; }
            if (triPred == truth) triHit++;
            int[] t3 = (td != null) ? td : bd;
            if (t3 != null && inTop(t3, truth, 3)) triTop3++;
        }

        System.out.println("==================================================");
        System.out.println(" GRAMMAR ORGAN -- held-out next-region prediction");
        System.out.println("   corpus: " + corpus);
        System.out.printf ("   %,d tokens, %d regions (+OOV), held-out test = last 10%% (%,d preds)%n", tokens.size(), K, total);
        System.out.println("==================================================");
        System.out.printf("   majority baseline (order-0):  top-1 %5.1f%%%n", pct(baseHit, total));
        System.out.printf("   region bigram   (order-1):    top-1 %5.1f%%   top-3 %5.1f%%%n", pct(biHit, total), pct(biTop3, total));
        System.out.printf("   region trigram  (order-2):    top-1 %5.1f%%   top-3 %5.1f%%   (%.0f%% of contexts backed off)%n",
                pct(triHit, total), pct(triTop3, total), pct(triBacked, total));
        System.out.println();
        double lift = pct(triHit, total) - pct(biHit, total);
        System.out.printf("   order-2 vs order-1 top-1 lift: %+.1f points  -> %s%n", lift,
                lift >= 2.0 ? "REAL higher-order structure (worth wiring in)" :
                lift > 0 ? "marginal" : "no gain (don't wire it)");
    }

    private static int argmax(int[] a) {
        int best = 0; for (int i = 1; i < a.length; i++) if (a[i] > a[best]) best = i; return best;
    }
    private static boolean inTop(int[] a, int target, int k) {
        int better = 0; int v = a[target];
        for (int x : a) if (x > v) better++;
        return better < k;
    }
    private static double pct(int n, int d) { return d == 0 ? 0 : 100.0 * n / d; }
}
