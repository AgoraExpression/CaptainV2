package com.geomind.hdc;

import java.io.BufferedReader;
import java.io.BufferedWriter;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * The chunk organ: recurring multi-word units (phrases/formulae) induced from the corpus by Re-Pair
 * (Sequitur-family grammar-by-compression). Measured to lift generated attested-trigram rate +6.4
 * points by emitting real phrases intact, so it earns a place in generation. Costly to induce, so it
 * persists to disk and is loaded at boot.
 */
public final class Chunks {

    private final Map<String, String[]> chunkFrom = new HashMap<>(); // firstWord -> the words of its chunk

    public int size() { return chunkFrom.size(); }
    public String[] chunkAt(String firstWord) { return chunkFrom.get(firstWord); }

    /** Induce chunks from a token stream via Re-Pair; keep the longest chunk (<= maxLen) per first word. */
    public static Chunks induce(List<String> toks, int maxRules, int minPair, int maxLen) {
        Map<String, Integer> id = new HashMap<>(); List<String> vocab = new ArrayList<>();
        int[] seq = new int[toks.size()];
        for (int i = 0; i < toks.size(); i++) { String w = toks.get(i); Integer x = id.get(w); if (x == null) { x = vocab.size(); id.put(w, x); vocab.add(w); } seq[i] = x; }
        int base = vocab.size();
        Map<Integer, int[]> rules = new HashMap<>(); int next = base; int[] s = seq.clone();
        for (int r = 0; r < maxRules; r++) {
            HashMap<Long, Integer> pc = new HashMap<>();
            for (int i = 0; i + 1 < s.length; i++) pc.merge(((long) s[i] << 32) | (s[i + 1] & 0xffffffffL), 1, Integer::sum);
            long bk = 0; int bc = 0; for (Map.Entry<Long, Integer> e : pc.entrySet()) if (e.getValue() > bc) { bc = e.getValue(); bk = e.getKey(); }
            if (bc < minPair) break;
            int a = (int) (bk >> 32), b = (int) (bk & 0xffffffffL), nid = next++;
            rules.put(nid, new int[]{a, b});
            int[] ns = new int[s.length]; int m = 0;
            for (int i = 0; i < s.length; ) { if (i + 1 < s.length && s[i] == a && s[i + 1] == b) { ns[m++] = nid; i += 2; } else ns[m++] = s[i++]; }
            s = java.util.Arrays.copyOf(ns, m);
        }
        Chunks c = new Chunks();
        for (int rid : rules.keySet()) {
            List<Integer> words = new ArrayList<>(); expand(rid, rules, base, words);
            if (words.size() < 2 || words.size() > maxLen) continue;
            String first = vocab.get(words.get(0));
            String[] cur = c.chunkFrom.get(first);
            if (cur == null || words.size() > cur.length) {
                String[] arr = new String[words.size()];
                for (int i = 0; i < arr.length; i++) arr[i] = vocab.get(words.get(i));
                c.chunkFrom.put(first, arr);
            }
        }
        return c;
    }

    private static void expand(int x, Map<Integer, int[]> rules, int base, List<Integer> out) {
        if (x < base) { out.add(x); return; }
        int[] r = rules.get(x); expand(r[0], rules, base, out); expand(r[1], rules, base, out);
    }

    public void save(Path file) {
        try (BufferedWriter w = Files.newBufferedWriter(file, StandardCharsets.UTF_8)) {
            for (Map.Entry<String, String[]> e : chunkFrom.entrySet()) { w.write(e.getKey()); w.write('\t'); w.write(String.join(" ", e.getValue())); w.write('\n'); }
        } catch (Exception ignored) { }
    }

    public static Chunks load(Path file) {
        Chunks c = new Chunks();
        if (!Files.exists(file)) return null;
        try (BufferedReader r = Files.newBufferedReader(file, StandardCharsets.UTF_8)) {
            String line;
            while ((line = r.readLine()) != null) {
                int t = line.indexOf('\t'); if (t < 0) continue;
                c.chunkFrom.put(line.substring(0, t), line.substring(t + 1).split(" "));
            }
        } catch (Exception e) { return null; }
        return c.chunkFrom.isEmpty() ? null : c;
    }
}
