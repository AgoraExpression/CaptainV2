package com.geomind.hdc;

import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * Organ 4/6 -- Predictive-coding hierarchy (Rao-Ballard), minimal + honest. Layer-1 predicts the next
 * region from the previous region (the order-1 model). Layer-2 maintains a SLOWER abstraction -- the
 * local "topic" = the dominant region over a trailing window (≈ the current clause/paragraph) -- and
 * conditions the prediction on it. The hierarchy's claim is that top-down context (topic) sharpens the
 * bottom-up next-region prediction. Held-out, OOV-free: does (prev-region + topic) beat (prev-region)?
 */
public final class PredictiveDemo {

    public static void main(String[] args) throws Exception {
        Path corpus = Path.of(args.length >= 1 ? args[0] : "corpus/library.txt");
        List<String> tokens = Tokenizer.tokenize(Files.readString(corpus, StandardCharsets.UTF_8));
        SemanticMemory sm = new SemanticMemory(2048, 20260521L, 2);
        sm.train(tokens, 8);
        SemanticReactor r = new SemanticReactor(sm);
        r.build(tokens, 0.58);
        int K = r.regionCount(), OOV = K, C = K + 1;

        int[] seq = new int[tokens.size()];
        for (int i = 0; i < tokens.size(); i++) { int g = r.regionOf(tokens.get(i)); seq[i] = g < 0 ? OOV : g; }

        int W = 12; // topic window
        int[] topic = new int[seq.length];
        int[] win = new int[C];
        for (int i = 0; i < seq.length; i++) {
            // topic = mode of regions in [i-W, i-1], ignoring OOV
            topic[i] = (i == 0) ? OOV : modeExcl(win, OOV);
            win[seq[i]]++;
            if (i - W >= 0) win[seq[i - W]]--;
        }

        int split = (int) (seq.length * 0.9);
        int[] uni = new int[C]; int[][] bi = new int[C][];
        Map<Long, int[]> ctx = new HashMap<>(); // (prev*C + topic) -> counts
        for (int i = 1; i < split; i++) {
            uni[seq[i]]++;
            if (bi[seq[i - 1]] == null) bi[seq[i - 1]] = new int[C];
            bi[seq[i - 1]][seq[i]]++;
            long key = (long) seq[i - 1] * C + topic[i];
            ctx.computeIfAbsent(key, k -> new int[C])[seq[i]]++;
        }
        int majority = argmax(uni);
        int total = 0, baseHit = 0, biHit = 0, pcHit = 0;
        for (int i = Math.max(1, split); i < seq.length; i++) {
            int truth = seq[i];
            if (truth == OOV) continue;
            total++;
            if (truth == majority) baseHit++;
            int[] bd = bi[seq[i - 1]];
            int biPred = bd == null ? majority : argmax(bd);
            if (biPred == truth) biHit++;
            int[] cd = ctx.get((long) seq[i - 1] * C + topic[i]);
            int pcPred = cd != null ? argmax(cd) : biPred;   // layer-2 backs off to layer-1
            if (pcPred == truth) pcHit++;
        }

        System.out.println("==================================================");
        System.out.println(" ORGAN 4/6 PREDICTIVE CODING -- held-out next-region (OOV-free)");
        System.out.printf ("   corpus: %s%n   %,d tokens, %d regions, topic window=%d, %,d preds%n", corpus, tokens.size(), K, W, total);
        System.out.println("==================================================");
        System.out.printf("   majority:                  top-1 %5.1f%%%n", pct(baseHit, total));
        System.out.printf("   layer-1 (prev region):     top-1 %5.1f%%%n", pct(biHit, total));
        System.out.printf("   layer-2 (prev + topic):    top-1 %5.1f%%%n", pct(pcHit, total));
        double lift = pct(pcHit, total) - pct(biHit, total);
        System.out.printf("%n   hierarchy lift: %+.1f points -> %s%n", lift,
                lift >= 2 ? "top-down context REALLY helps (wire it in)" : lift > 0.3 ? "modest help" : "no gain (drop it)");
    }

    private static int modeExcl(int[] counts, int excl) {
        int best = excl, bestC = -1;
        for (int i = 0; i < counts.length; i++) { if (i == excl) continue; if (counts[i] > bestC) { bestC = counts[i]; best = i; } }
        return bestC <= 0 ? excl : best;
    }
    private static int argmax(int[] a) { int b = 0; for (int i = 1; i < a.length; i++) if (a[i] > a[b]) b = i; return b; }
    private static double pct(int n, int d) { return d == 0 ? 0 : 100.0 * n / d; }
}
