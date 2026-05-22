package com.geomind.hdc;

import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;

/**
 * Foundation test for {@link SemanticMemory}: train context fingerprints on a real corpus and ask
 * whether geometry-from-usage actually discovers structure. If a word's context-nearest-neighbours
 * are plausibly related (function words with function words, names with names, etc.), then the
 * property basis we build on top is standing on real ground, not a plant.
 */
public final class SemanticDemo {

    public static void main(String[] args) throws Exception {
        int dim = 2048;
        long seed = 20260521L;
        Path corpus = Path.of("corpus", "enoch.txt");

        String text = Files.readString(corpus, StandardCharsets.UTF_8);
        List<String> tokens = Tokenizer.tokenize(text);

        System.out.println("==================================================");
        System.out.println(" SEMANTIC MEMORY  -- geometry learned from usage (distributional)");
        System.out.printf ("   corpus=%s  tokens=%,d  dim=%d  window=+/-2%n", corpus, tokens.size(), dim);
        System.out.println("==================================================");

        SemanticMemory sm = new SemanticMemory(dim, seed, 2);
        sm.train(tokens, 8); // keep words seen >= 8 times
        System.out.printf("   kept vocabulary (freq>=8): %,d words%n", sm.vocabulary().size());

        String[] queries = {"lord", "earth", "heaven", "great", "king", "spirits",
                            "righteous", "and", "him", "shall"};
        System.out.println();
        System.out.println("   context-nearest-neighbours (does usage cluster meaning?)");
        System.out.println("   --------------------------------------------------------");
        for (String q : queries) {
            if (sm.fingerprint(q) == null) { System.out.printf("   %-10s : (not in kept vocab)%n", q); continue; }
            System.out.printf("   %-10s : %s%n", q, String.join(", ", sm.neighbours(q, 6)));
        }

        System.out.println();
        System.out.println("Read-out: if neighbours share grammatical role / topic, the geometry is real");
        System.out.println("and the conceptor clamps will have meaningful regions to clamp onto.");
    }
}
