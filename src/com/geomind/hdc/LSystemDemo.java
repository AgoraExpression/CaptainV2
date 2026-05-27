package com.geomind.hdc;

import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * Frontier idea -- L-systems (Lindenmayer): grammar as parallel rewrite rules; a sentence is a
 * developmental unfolding of nonterminals into terminals. Here the productions are the chunk rules
 * Re-Pair induced (rule -> [a,b]); generation walks at the CHUNK level (nonterminals) and unfolds each
 * to words. The claim vs word-level generation: output should be built from real phrase-structure.
 *
 * <p>Honest test: chunk-coverage (% of output words that came from a learned multi-word chunk) and
 * attested-bigram rate (% of adjacent word pairs that actually occur in the corpus -- a grammaticality
 * proxy), vs a plain word-bigram generator.</p>
 */
public final class LSystemDemo {

    static final int MAX_RULES = 600, MIN_PAIR = 20;

    public static void main(String[] args) throws Exception {
        Path corpus = Path.of(args.length >= 1 ? args[0] : "corpus/library.txt");
        List<String> toks = Tokenizer.tokenize(Files.readString(corpus, StandardCharsets.UTF_8));

        Map<String, Integer> id = new HashMap<>(); List<String> vocab = new ArrayList<>();
        int[] seq = new int[toks.size()];
        for (int i = 0; i < toks.size(); i++) { String w = toks.get(i); Integer x = id.get(w); if (x == null) { x = vocab.size(); id.put(w, x); vocab.add(w); } seq[i] = x; }
        int base = vocab.size();
        Set<Long> corpusBigrams = new HashSet<>();
        for (int i = 0; i + 1 < seq.length; i++) corpusBigrams.add(((long) seq[i] << 32) | (seq[i + 1] & 0xffffffffL));

        // Re-Pair -> chunk rules (the L-system productions)
        Map<Integer, int[]> rules = new HashMap<>(); int next = base;
        int[] s = seq.clone();
        for (int r = 0; r < MAX_RULES; r++) {
            HashMap<Long, Integer> pc = new HashMap<>();
            for (int i = 0; i + 1 < s.length; i++) pc.merge(((long) s[i] << 32) | (s[i + 1] & 0xffffffffL), 1, Integer::sum);
            long bk = 0; int bc = 0; for (Map.Entry<Long, Integer> e : pc.entrySet()) if (e.getValue() > bc) { bc = e.getValue(); bk = e.getKey(); }
            if (bc < MIN_PAIR) break;
            int a = (int) (bk >> 32), b = (int) (bk & 0xffffffffL), nid = next++;
            rules.put(nid, new int[]{a, b});
            int[] ns = new int[s.length]; int m = 0;
            for (int i = 0; i < s.length; ) { if (i + 1 < s.length && s[i] == a && s[i + 1] == b) { ns[m++] = nid; i += 2; } else ns[m++] = s[i++]; }
            s = java.util.Arrays.copyOf(ns, m);
        }
        // top-level (chunk) bigram over the compressed stream
        Map<Integer, Map<Integer, Integer>> topBi = new HashMap<>();
        for (int i = 0; i + 1 < s.length; i++) topBi.computeIfAbsent(s[i], k -> new HashMap<>()).merge(s[i + 1], 1, Integer::sum);

        // word-level bigram (baseline generator)
        Map<Integer, Map<Integer, Integer>> wBi = new HashMap<>();
        for (int i = 0; i + 1 < seq.length; i++) wBi.computeIfAbsent(seq[i], k -> new HashMap<>()).merge(seq[i + 1], 1, Integer::sum);

        // generate ~200 words each way
        List<Integer> lsysWords = genChunks(s[0], topBi, rules, base, 80);
        List<Integer> wordWords = genWords(seq[0], wBi, 200);

        System.out.println("==================================================");
        System.out.println(" L-SYSTEM (chunk-unfold) vs word-level generation");
        System.out.printf ("   %,d tokens, %d chunk rules%n", toks.size(), rules.size());
        System.out.println("==================================================");
        report("L-system (chunk unfold)", lsysWords, corpusBigrams);
        System.out.printf("      chunk-coverage (words inside real phrases): %.1f%%%n", lsysWords.isEmpty() ? 0 : 100.0 * lastCovered / lsysWords.size());
        report("word-bigram baseline   ", wordWords, corpusBigrams);
        System.out.println("      chunk-coverage: 0.0% (word-by-word has no phrase structure)");
        System.out.println();
        System.out.println("   L-system sample: " + sample(lsysWords, vocab, 40));
    }

    static int lastCovered = 0;   // words emitted inside a multi-word chunk
    // unfold chunks: walk top-level chunk bigram, expand each chunk to words
    private static List<Integer> genChunks(int start, Map<Integer, Map<Integer, Integer>> topBi, Map<Integer, int[]> rules, int base, int nChunks) {
        List<Integer> out = new ArrayList<>(); int cur = start; lastCovered = 0;
        Set<Integer> visited = new HashSet<>();
        for (int c = 0; c < nChunks; c++) {
            int before = out.size();
            expand(cur, rules, base, out);
            if (cur >= base) lastCovered += out.size() - before;  // this top symbol was a chunk
            Map<Integer, Integer> nx = topBi.get(cur);
            if (nx == null || nx.isEmpty()) break;
            cur = argmaxUnvisited(nx, visited);                   // avoid trivial 2-cycle loops
            if (cur < 0) break;
            visited.add(cur);
        }
        return out;
    }
    private static int argmaxUnvisited(Map<Integer, Integer> d, Set<Integer> visited) {
        int b = -1, bc = -1; for (Map.Entry<Integer, Integer> e : d.entrySet()) if (!visited.contains(e.getKey()) && e.getValue() > bc) { bc = e.getValue(); b = e.getKey(); } return b;
    }
    private static void expand(int x, Map<Integer, int[]> rules, int base, List<Integer> out) {
        if (x < base) { out.add(x); return; }
        int[] r = rules.get(x); expand(r[0], rules, base, out); expand(r[1], rules, base, out);
    }
    private static List<Integer> genWords(int start, Map<Integer, Map<Integer, Integer>> wBi, int n) {
        List<Integer> out = new ArrayList<>(); int cur = start; out.add(cur);
        for (int i = 0; i < n; i++) { Map<Integer, Integer> nx = wBi.get(cur); if (nx == null) break; cur = argmax(nx); out.add(cur); }
        return out;
    }

    private static void report(String name, List<Integer> words, Set<Long> corpusBigrams) {
        if (words.size() < 2) { System.out.printf("   %s: (too short)%n", name); return; }
        int attested = 0;
        for (int i = 0; i + 1 < words.size(); i++) if (corpusBigrams.contains(((long) words.get(i) << 32) | (words.get(i + 1) & 0xffffffffL))) attested++;
        System.out.printf("   %s: %,d words, attested-bigram rate %5.1f%%%n", name, words.size(), 100.0 * attested / (words.size() - 1));
    }
    private static int argmax(Map<Integer, Integer> d) { int b = -1, bc = -1; for (Map.Entry<Integer, Integer> e : d.entrySet()) if (e.getValue() > bc) { bc = e.getValue(); b = e.getKey(); } return b; }
    private static String sample(List<Integer> w, List<String> vocab, int n) {
        StringBuilder sb = new StringBuilder(); for (int i = 0; i < Math.min(n, w.size()); i++) sb.append(vocab.get(w.get(i))).append(' '); return sb.toString().trim();
    }
}
