package com.geomind.hdc;

import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

/**
 * Multi-membership + Formal Concept Analysis, the CPU/Boolean way.
 *
 * <p>The grab-bag problem came from forcing each word into ONE region. Here a word lights up every
 * property region it is close to (multi-membership) -- so regions become overlapping topological
 * features, not rival boxes. On top of that we run a fragment of FCA: a <b>concept</b> is just the
 * set of words that share a set of properties, computed as the <b>intersection of bit-arrays</b>
 * (AND). No floats, no matrix multiply -- the relation matrix <i>emerges</i> from the overlaps and
 * lives implicitly in the bits. CPUs are gods of exactly this.</p>
 */
public final class FcaDemo {

    public static void main(String[] args) throws Exception {
        int dim = 2048;
        long seed = 20260521L;
        Path corpus = Files.exists(Path.of("corpus", "library.txt"))
                ? Path.of("corpus", "library.txt") : Path.of("corpus", "enoch.txt");
        List<String> tokens = Tokenizer.tokenize(Files.readString(corpus, StandardCharsets.UTF_8));

        System.out.println("==================================================");
        System.out.println(" FCA  -- multi-membership + Boolean concept lattice (pure CPU)");
        System.out.printf ("   corpus=%s  tokens=%,d  dim=%d%n", corpus, tokens.size(), dim);
        System.out.println("==================================================");

        SemanticMemory sm = new SemanticMemory(dim, seed, 2);
        sm.train(tokens, 8);
        List<String> words = new ArrayList<>(sm.vocabulary());

        // cluster contrastive fingerprints into property regions, then SHARPEN (coalesce)
        PropertyBasis basis = new PropertyBasis(dim, 0.58);
        for (String w : words) basis.observe(sm.fingerprint(w));
        int before = basis.size();
        basis.coalesce(0.60, 6);  // merge near-duplicate regions, fold regions with < 6 members
        int R = basis.size();
        System.out.printf("   words=%d  property regions: %d -> %d after coalesce%n", words.size(), before, R);

        // MULTI-MEMBERSHIP: each word belongs to its top-3 nearest regions (not just argmax)
        int W = words.size();
        long[][] extent = new long[R][(W + 63) / 64];   // extent[r] = bit-array of words with property r
        int[][] propsOf = new int[W][];
        for (int wi = 0; wi < W; wi++) {
            Hypervector f = sm.fingerprint(words.get(wi));
            int[] top = topRegions(f, basis, 3);
            propsOf[wi] = top;
            for (int r : top) extent[r][wi >>> 6] |= (1L << (wi & 63));
        }

        // label each region by its 3 most frequent member words
        String[] label = new String[R];
        for (int r = 0; r < R; r++) label[r] = labelRegion(r, extent[r], words, sm);

        // a few words showing they now carry MULTIPLE properties
        System.out.println();
        System.out.println("   multi-membership (one word, several property regions):");
        for (String probe : new String[]{"king", "queen", "knight", "sword", "battle", "lord", "war", "soul", "death"}) {
            int wi = words.indexOf(probe);
            if (wi < 0) continue;
            StringBuilder sb = new StringBuilder();
            for (int r : propsOf[wi]) sb.append(" [").append(label[r]).append(']');
            System.out.printf("     %-8s ->%s%n", probe, sb);
        }

        // FCA: concepts = bit-AND intersections of property extents (the emergent relation matrix)
        System.out.println();
        System.out.println("   strongest formal concepts (words sharing TWO properties = extent AND extent):");
        record Concept(int a, int b, int size) { }
        List<Concept> concepts = new ArrayList<>();
        for (int a = 0; a < R; a++)
            for (int b = a + 1; b < R; b++) {
                int n = popcountAnd(extent[a], extent[b]);
                if (n >= 3) concepts.add(new Concept(a, b, n));
            }
        concepts.sort((x, y) -> y.size() - x.size());
        for (int k = 0; k < Math.min(6, concepts.size()); k++) {
            Concept c = concepts.get(k);
            System.out.printf("     [%s] AND [%s]  -> %d words: %s%n",
                    label[c.a()], label[c.b()], c.size(), sharedWords(extent[c.a()], extent[c.b()], words, 6));
        }

        System.out.println();
        System.out.println("Read-out: words now occupy overlapping regions, and meaning emerges as the");
        System.out.println("INTERSECTION of property bit-arrays -- a concept lattice built with AND gates,");
        System.out.println("not a stored matrix. This is the structure FCA needed, native to the CPU.");
    }

    private static int[] topRegions(Hypervector f, PropertyBasis basis, int k) {
        int R = basis.size();
        double[] sim = new double[R];
        Integer[] idx = new Integer[R];
        for (int r = 0; r < R; r++) { sim[r] = f.similarity(basis.prototype(r)); idx[r] = r; }
        java.util.Arrays.sort(idx, (a, b) -> Double.compare(sim[b], sim[a]));
        int[] out = new int[Math.min(k, R)];
        for (int i = 0; i < out.length; i++) out[i] = idx[i];
        return out;
    }

    private static String labelRegion(int r, long[] ext, List<String> words, SemanticMemory sm) {
        List<Integer> members = new ArrayList<>();
        for (int wi = 0; wi < words.size(); wi++) if ((ext[wi >>> 6] & (1L << (wi & 63))) != 0) members.add(wi);
        members.sort((a, b) -> sm.frequency(words.get(b)) - sm.frequency(words.get(a)));
        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < Math.min(3, members.size()); i++) {
            if (i > 0) sb.append('/');
            sb.append(words.get(members.get(i)));
        }
        return sb.length() == 0 ? "r" + r : sb.toString();
    }

    private static int popcountAnd(long[] a, long[] b) {
        int n = 0;
        for (int i = 0; i < a.length; i++) n += Long.bitCount(a[i] & b[i]);
        return n;
    }

    private static String sharedWords(long[] a, long[] b, List<String> words, int max) {
        StringBuilder sb = new StringBuilder();
        int shown = 0;
        for (int wi = 0; wi < words.size() && shown < max; wi++)
            if (((a[wi >>> 6] & b[wi >>> 6]) & (1L << (wi & 63))) != 0) { sb.append(' ').append(words.get(wi)); shown++; }
        return sb.toString();
    }
}
