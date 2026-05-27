package com.geomind.hdc;

import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * Seq frontier B -- grammar by compression (Re-Pair, the Nevill-Manning/Witten Sequitur family, unified
 * with byte-pair chunking). Repeatedly find the most frequent adjacent pair of symbols and replace ALL
 * its occurrences with a new rule symbol, recursively. The result is a hierarchical context-free
 * grammar induced from the corpus with zero supervision, deterministic, pure integer, no backprop --
 * and its rules are exactly the recurring multi-word CHUNKS (phrases, formulae) of the language.
 *
 * <p>Honest test: how much does it compress, and do the learned rules look like meaningful phrases
 * (the unit a real grammar/sequence layer should operate on, instead of single words)?</p>
 */
public final class RepairDemo {

    static final int MAX_RULES = 1500;
    static final int MIN_PAIR  = 15;     // a pair must recur at least this often to become a rule

    public static void main(String[] args) throws Exception {
        Path corpus = Path.of(args.length >= 1 ? args[0] : "corpus/library.txt");
        List<String> toks = Tokenizer.tokenize(Files.readString(corpus, StandardCharsets.UTF_8));

        // map words -> ids
        Map<String, Integer> id = new HashMap<>();
        List<String> vocab = new ArrayList<>();
        int[] seq = new int[toks.size()];
        for (int i = 0; i < toks.size(); i++) {
            String w = toks.get(i);
            Integer x = id.get(w);
            if (x == null) { x = vocab.size(); id.put(w, x); vocab.add(w); }
            seq[i] = x;
        }
        int baseVocab = vocab.size();
        int original = seq.length;
        Map<Integer, int[]> rules = new HashMap<>();   // ruleId -> {a,b}
        int nextId = baseVocab;

        for (int rule = 0; rule < MAX_RULES; rule++) {
            // count adjacent pairs
            HashMap<Long, Integer> pc = new HashMap<>();
            for (int i = 0; i + 1 < seq.length; i++) {
                long key = ((long) seq[i] << 32) | (seq[i + 1] & 0xffffffffL);
                pc.merge(key, 1, Integer::sum);
            }
            long bestKey = 0; int bestCount = 0;
            for (Map.Entry<Long, Integer> e : pc.entrySet()) if (e.getValue() > bestCount) { bestCount = e.getValue(); bestKey = e.getKey(); }
            if (bestCount < MIN_PAIR) break;
            int a = (int) (bestKey >> 32), b = (int) (bestKey & 0xffffffffL);
            int nid = nextId++;
            rules.put(nid, new int[]{a, b});
            // replace all non-overlapping occurrences
            int[] ns = new int[seq.length]; int m = 0;
            for (int i = 0; i < seq.length; ) {
                if (i + 1 < seq.length && seq[i] == a && seq[i + 1] == b) { ns[m++] = nid; i += 2; }
                else ns[m++] = seq[i++];
            }
            seq = java.util.Arrays.copyOf(ns, m);
        }

        int grammarSize = seq.length;
        for (int[] rhs : rules.values()) grammarSize += rhs.length;

        System.out.println("==================================================");
        System.out.println(" SEQ-B  grammar by compression (Re-Pair / Sequitur)");
        System.out.printf ("   corpus: %s%n   %,d tokens, %,d word types%n", corpus, original, baseVocab);
        System.out.println("==================================================");
        System.out.printf("   rules induced: %,d   (min recurrence %d)%n", rules.size(), MIN_PAIR);
        System.out.printf("   sequence reduced: %,d -> %,d symbols  (%.1f%% shorter)%n", original, seq.length, 100.0 * (original - seq.length) / original);
        System.out.printf("   grammar size (rules+reduced): %,d  ->  compression %.2fx%n", grammarSize, (double) original / grammarSize);

        // show the meatiest learned chunks (longest expansions) -- do they look like real phrases?
        List<int[]> shown = new ArrayList<>();
        List<Integer> ids = new ArrayList<>(rules.keySet());
        ids.sort((x, y) -> Integer.compare(expandLen(y, rules, baseVocab), expandLen(x, rules, baseVocab)));
        System.out.println("\n   longest learned chunks (recurring phrases the grammar discovered):");
        int c = 0;
        for (int rid : ids) {
            String phrase = expand(rid, rules, baseVocab, vocab);
            if (phrase.split(" ").length < 3) continue;
            System.out.println("     \"" + phrase + "\"");
            if (++c >= 15) break;
        }
    }

    private static int expandLen(int x, Map<Integer, int[]> rules, int base) {
        if (x < base) return 1;
        int[] r = rules.get(x);
        return expandLen(r[0], rules, base) + expandLen(r[1], rules, base);
    }
    private static String expand(int x, Map<Integer, int[]> rules, int base, List<String> vocab) {
        if (x < base) return vocab.get(x);
        int[] r = rules.get(x);
        return expand(r[0], rules, base, vocab) + " " + expand(r[1], rules, base, vocab);
    }
}
