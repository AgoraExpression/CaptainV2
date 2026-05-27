package com.geomind.hdc;

import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * Grammar organ, step 2 (the corrected substrate): SYNTACTIC fingerprints, distinct from the semantic
 * regions. A word's syntactic identity is its <i>immediate-neighbour frame</i> &mdash; what tends to
 * sit one slot to its left and right (where the frequent function words live). In VSA: bundle, over
 * every occurrence, {@code ρ⁻¹(id[left]) ⊕ ρ¹(id[right])} using fixed word-identity atoms and the
 * permutation operator for left/right position. Words sharing local frames (all the nouns after
 * "the", all the verbs after "to") land near each other; cluster those into syntactic classes.
 *
 * <p>Decisive test (same held-out protocol as the semantic grammar demo): do syntactic-class
 * sequences predict the next class far better than the semantic regions' ~50%? If yes, this &mdash;
 * not the topical regions &mdash; is the substrate a real grammar organ must stand on.</p>
 */
public final class SyntaxDemo {

    public static void main(String[] args) throws Exception {
        Path corpus = Path.of(args.length >= 1 ? args[0] : "corpus/library.txt");
        List<String> tokens = Tokenizer.tokenize(Files.readString(corpus, StandardCharsets.UTF_8));
        int dim = Hyperspace.DEFAULT_DIMENSION;
        Hyperspace space = new Hyperspace(dim, 20260526L);

        // frequencies
        Map<String, Integer> freq = new HashMap<>();
        for (String w : tokens) freq.merge(w, 1, Integer::sum);

        // word-identity atoms (lazy), with cached left/right permutations
        Map<String, Hypervector> idLeft = new HashMap<>();   // ρ⁻¹(id[w]) : "w was to my left"
        Map<String, Hypervector> idRight = new HashMap<>();  // ρ¹(id[w])  : "w was to my right"
        Map<String, Hypervector> id = new HashMap<>();
        java.util.function.Function<String, Hypervector> atom = w -> id.computeIfAbsent(w, k -> space.atom());

        // syntactic tallies: model many more words (lower floor) so the sequence is less OOV-fragmented
        int minFreq = 3;
        Map<String, int[]> syn = new HashMap<>();
        Map<String, Integer> occ = new HashMap<>();
        for (int i = 0; i < tokens.size(); i++) {
            String w = tokens.get(i);
            if (freq.get(w) < minFreq) continue;
            int[] tal = syn.computeIfAbsent(w, k -> new int[dim]);
            int added = 0;
            if (i > 0) {
                String l = tokens.get(i - 1);
                Hypervector lp = idLeft.computeIfAbsent(l, k -> atom.apply(l).permute(-1));
                for (int b = 0; b < dim; b++) tal[b] += lp.getBit(b) ? 1 : -1;
                added++;
            }
            if (i < tokens.size() - 1) {
                String rr = tokens.get(i + 1);
                Hypervector rp = idRight.computeIfAbsent(rr, k -> atom.apply(rr).permute(1));
                for (int b = 0; b < dim; b++) tal[b] += rp.getBit(b) ? 1 : -1;
                added++;
            }
            occ.merge(w, added, Integer::sum);
        }
        // CONTRASTIVE syntactic fingerprints: divide each word's frame-tally by its occurrences (rate),
        // then subtract the GLOBAL mean frame per bit. This removes the common frame every word shares
        // (the ubiquitous function-word neighbours) and keeps only what makes THIS word's frame
        // distinctive -- so noun-frames separate from verb-frames instead of all collapsing together.
        double[] mean = new double[dim];
        int numWords = syn.size();
        for (Map.Entry<String, int[]> e : syn.entrySet()) {
            int o = Math.max(1, occ.get(e.getKey())); int[] t = e.getValue();
            for (int b = 0; b < dim; b++) mean[b] += (double) t[b] / o;
        }
        for (int b = 0; b < dim; b++) mean[b] /= numWords;
        Map<String, Hypervector> synFP = new HashMap<>();
        for (Map.Entry<String, int[]> e : syn.entrySet()) {
            int o = Math.max(1, occ.get(e.getKey())); int[] t = e.getValue();
            long[] w = new long[dim / 64];
            for (int b = 0; b < dim; b++) if ((double) t[b] / o - mean[b] >= 0) w[b >>> 6] |= (1L << (b & 63));
            synFP.put(e.getKey(), Hypervector.of(dim, w));
        }

        // cluster into syntactic classes -- finer (higher join threshold, minimal coalesce) to split
        // the noun megaclass into real POS-sized groups
        PropertyBasis classes = new PropertyBasis(dim, 0.58);
        for (Hypervector v : synFP.values()) classes.observe(v);
        classes.coalesce(0.92, 2);
        int K = classes.size();
        Map<String, Integer> wordClass = new HashMap<>();
        for (Map.Entry<String, Hypervector> e : synFP.entrySet()) {
            int best = 0; double bs = Double.NEGATIVE_INFINITY;
            for (int p = 0; p < K; p++) { double s = e.getValue().similarity(classes.prototype(p)); if (s > bs) { bs = s; best = p; } }
            wordClass.put(e.getKey(), best);
        }

        // held-out next-class prediction (same protocol as GrammarDemo)
        int OOV = K, C = K + 1;
        int[] seq = new int[tokens.size()];
        for (int i = 0; i < tokens.size(); i++) seq[i] = wordClass.getOrDefault(tokens.get(i), OOV);
        int split = (int) (seq.length * 0.9);
        int[] uni = new int[C]; int[][] bi = new int[C][]; Map<Long, int[]> tri = new HashMap<>();
        for (int i = 0; i < split; i++) {
            uni[seq[i]]++;
            if (i >= 1) { if (bi[seq[i-1]] == null) bi[seq[i-1]] = new int[C]; bi[seq[i-1]][seq[i]]++; }
            if (i >= 2) { long key = (long) seq[i-2]*C + seq[i-1]; tri.computeIfAbsent(key, k -> new int[C])[seq[i]]++; }
        }
        int majority = argmax(uni);
        int total=0, baseHit=0, biHit=0, triHit=0, biTop3=0, triTop3=0;
        for (int i = split + 2; i < seq.length; i++) {
            int truth = seq[i];
            if (truth == OOV) continue;          // OOV-FREE metric: only score predictions of real classes
            total++;
            if (truth == majority) baseHit++;
            int[] bd = bi[seq[i-1]];
            int biPred = bd == null ? majority : argmax(bd);
            if (biPred == truth) biHit++;
            if (bd != null && inTop(bd, truth, 3)) biTop3++;
            long key = (long) seq[i-2]*C + seq[i-1];
            int[] td = tri.get(key);
            int triPred = td != null ? argmax(td) : (bd == null ? majority : argmax(bd));
            if (triPred == truth) triHit++;
            int[] t3 = td != null ? td : bd;
            if (t3 != null && inTop(t3, truth, 3)) triTop3++;
        }

        System.out.println("==================================================");
        System.out.println(" SYNTACTIC CLASSES -- held-out next-class prediction");
        System.out.printf ("   corpus: %s%n   %,d tokens, %d syntactic classes (+OOV), %,d held-out preds%n", corpus, tokens.size(), K, total);
        System.out.println("==================================================");
        System.out.printf("   majority baseline:  top-1 %5.1f%%%n", pct(baseHit, total));
        System.out.printf("   class bigram:       top-1 %5.1f%%   top-3 %5.1f%%%n", pct(biHit, total), pct(biTop3, total));
        System.out.printf("   class trigram:      top-1 %5.1f%%   top-3 %5.1f%%%n", pct(triHit, total), pct(triTop3, total));
        System.out.printf("%n   vs the SEMANTIC region grammar (~50.5%% bigram): %s%n",
                pct(biHit, total) - 50.5 >= 8 ? "SYNTAX is a far better substrate -- build the grammar here" :
                pct(biHit, total) - 50.5 > 0 ? "modestly better" : "no better");
        // show a few classes to eyeball whether they look POS-like
        System.out.println();
        System.out.println("   sample classes (do they look like parts of speech?):");
        Map<Integer, List<String>> byClass = new HashMap<>();
        for (Map.Entry<String, Integer> e : wordClass.entrySet()) byClass.computeIfAbsent(e.getValue(), k -> new ArrayList<>()).add(e.getKey());
        int shown = 0;
        for (Map.Entry<Integer, List<String>> e : byClass.entrySet()) {
            if (e.getValue().size() < 6) continue;
            System.out.printf("   class %-3d: %s%n", e.getKey(), String.join(", ", e.getValue().subList(0, Math.min(10, e.getValue().size()))));
            if (++shown >= 8) break;
        }
    }

    private static Hypervector signOf(int[] t, int dim) {
        long[] w = new long[dim / 64];
        for (int i = 0; i < t.length; i++) if (t[i] >= 0) w[i >>> 6] |= (1L << (i & 63));
        return Hypervector.of(dim, w);
    }
    private static int argmax(int[] a) { int b = 0; for (int i = 1; i < a.length; i++) if (a[i] > a[b]) b = i; return b; }
    private static boolean inTop(int[] a, int target, int k) { int better = 0, v = a[target]; for (int x : a) if (x > v) better++; return better < k; }
    private static double pct(int n, int d) { return d == 0 ? 0 : 100.0 * n / d; }
}
