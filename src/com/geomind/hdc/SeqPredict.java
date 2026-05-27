package com.geomind.hdc;

import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * Seq frontier A -- the decisive "beat n-grams" test. Held-out next-WORD prediction (word level, since
 * region level was order-1 saturated). All models on one field: fixed bigram (ctx=1), fixed trigram
 * (ctx=2), and VARIABLE-ORDER (PPM/suffix-style: use the longest context that has training evidence,
 * backing off). Reports top-1 and top-5 on the held-out last 10%. If variable-order beats fixed
 * trigram, the fixed-order ceiling is real and beatable; if not, even unbounded context can't help.
 */
public final class SeqPredict {

    static final int MAXC = 5;          // max context length tried
    static final int MINCOUNT = 2;      // a context must have >= this many observations to be trusted

    public static void main(String[] args) throws Exception {
        Path corpus = Path.of(args.length >= 1 ? args[0] : "corpus/library.txt");
        List<String> toks = Tokenizer.tokenize(Files.readString(corpus, StandardCharsets.UTF_8));
        int n = toks.size();
        int split = (int) (n * 0.9);

        @SuppressWarnings("unchecked")
        Map<String, Map<String, Integer>>[] m = new HashMap[MAXC + 1];
        for (int c = 1; c <= MAXC; c++) m[c] = new HashMap<>();
        Map<String, Integer> uni = new HashMap<>();
        for (int i = 0; i < split; i++) {
            uni.merge(toks.get(i), 1, Integer::sum);
            for (int c = 1; c <= MAXC; c++) {
                if (i - c < 0) continue;
                String ctx = ctx(toks, i, c);
                m[c].computeIfAbsent(ctx, k -> new HashMap<>()).merge(toks.get(i), 1, Integer::sum);
            }
        }
        String uniTop = argmax(uni);

        int total = 0;
        int biTop1 = 0, triTop1 = 0, varTop1 = 0, biTop5 = 0, triTop5 = 0, varTop5 = 0;
        long varOrderSum = 0;
        for (int i = split; i < n; i++) {
            if (i < MAXC) continue;
            String truth = toks.get(i);
            total++;

            Map<String, Integer> bi = m[1].get(ctx(toks, i, 1));
            Map<String, Integer> tri = m[2].get(ctx(toks, i, 2));
            String bp = top1(bi, uniTop), tp = top1(tri, uniTop);
            if (bp != null && bp.equals(truth)) biTop1++;
            if (bi != null ? inTop(bi, truth, 5) : truth.equals(uniTop)) biTop5++;
            if (tp != null && tp.equals(truth)) triTop1++;
            if (tri != null ? inTop(tri, truth, 5) : truth.equals(uniTop)) triTop5++;

            Map<String, Integer> chosen = null; int order = 0;
            for (int c = MAXC; c >= 1; c--) {
                Map<String, Integer> d = m[c].get(ctx(toks, i, c));
                if (d != null && sum(d) >= MINCOUNT) { chosen = d; order = c; break; }
            }
            varOrderSum += order;
            String vp = top1(chosen, uniTop);
            if (vp != null && vp.equals(truth)) varTop1++;
            if (chosen != null ? inTop(chosen, truth, 5) : truth.equals(uniTop)) varTop5++;
        }

        System.out.println("==================================================");
        System.out.println(" SEQ-A  held-out NEXT-WORD prediction (the n-gram wall)");
        System.out.printf ("   corpus: %s%n   %,d tokens, %,d held-out preds, max ctx=%d%n", corpus, n, total, MAXC);
        System.out.println("==================================================");
        System.out.printf("   fixed bigram  (ctx1):   top-1 %5.2f%%   top-5 %5.1f%%%n", pct(biTop1, total), pct(biTop5, total));
        System.out.printf("   fixed trigram (ctx2):   top-1 %5.2f%%   top-5 %5.1f%%%n", pct(triTop1, total), pct(triTop5, total));
        System.out.printf("   VARIABLE order(<=%d):    top-1 %5.2f%%   top-5 %5.1f%%   (avg order used %.2f)%n",
                MAXC, pct(varTop1, total), pct(varTop5, total), (double) varOrderSum / total);
        double lift = pct(varTop1, total) - pct(triTop1, total);
        System.out.printf("%n   variable vs fixed-trigram top-1: %+.2f points -> %s%n", lift,
                lift >= 1.0 ? "longer context HELPS (order ceiling is beatable)" :
                lift > 0.1 ? "marginal" : "no gain (n-gram wall is intrinsic at word level)");
    }

    private static String ctx(List<String> t, int i, int c) {
        StringBuilder sb = new StringBuilder();
        for (int k = i - c; k < i; k++) sb.append(t.get(k)).append('|');
        return sb.toString();
    }
    private static int sum(Map<String, Integer> d) { int s = 0; if (d != null) for (int v : d.values()) s += v; return s; }
    private static String top1(Map<String, Integer> d, String fallback) {
        if (d == null || d.isEmpty()) return fallback;
        String best = null; int bc = -1;
        for (Map.Entry<String, Integer> e : d.entrySet()) if (e.getValue() > bc) { bc = e.getValue(); best = e.getKey(); }
        return best;
    }
    private static boolean inTop(Map<String, Integer> d, String truth, int k) {
        if (d == null) return false;
        Integer v = d.get(truth); if (v == null) return false;
        int better = 0; for (int x : d.values()) if (x > v) better++;
        return better < k;
    }
    private static String argmax(Map<String, Integer> d) {
        String best = null; int bc = -1;
        for (Map.Entry<String, Integer> e : d.entrySet()) if (e.getValue() > bc) { bc = e.getValue(); best = e.getKey(); }
        return best;
    }
    private static double pct(int a, int b) { return b == 0 ? 0 : 100.0 * a / b; }
}
