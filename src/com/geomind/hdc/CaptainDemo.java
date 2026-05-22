package com.geomind.hdc;

import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * The whole reactor in one session: perception (learned fingerprints), projection (regions),
 * logic (region-transition prior), fluency (trigram), attention (goal-conditioned focus), and
 * consolidation (dreaming). This is "using Captain like a human" end-to-end, reproducibly.
 */
public final class CaptainDemo {

    public static void main(String[] args) throws Exception {
        int dim = 2048;
        long seed = 20260521L;
        List<String> tokens = Tokenizer.tokenize(
                Files.readString(Path.of("corpus", "enoch.txt"), StandardCharsets.UTF_8));

        System.out.println("==================================================");
        System.out.println(" CAPTAIN  -- the full reactor, one session");
        System.out.println("==================================================");

        SemanticMemory sm = new SemanticMemory(dim, seed, 2);
        sm.train(tokens, 8);
        SemanticReactor reactor = new SemanticReactor(sm);
        reactor.build(tokens, 0.58);
        System.out.printf("   learned %,d words -> %d property regions%n",
                sm.vocabulary().size(), reactor.regionCount());

        // ---- talk to it (constraint-clamped generation) ----
        System.out.println();
        System.out.println("1. TALKING (logic sets the region, fluency polishes)");
        System.out.println("--------------------------------------------------");
        String[][] prompts = {{"the", "lord", "of", "spirits"}, {"and", "i", "saw"}, {"in", "those", "days"}};
        for (String[] p : prompts)
            System.out.printf("   you> %s%n   cap> %s%n", String.join(" ", p), reactor.generate(List.of(p), 16));

        // ---- why did you say that? (interpretable) ----
        System.out.println();
        System.out.println("2. WHY? (the reasoning is inspectable)");
        System.out.println("--------------------------------------------------");
        System.out.println("   " + reactor.explain("lord", "the"));
        System.out.println("   " + reactor.explain("i", "and"));

        // ---- attention: spotlight the few items most relevant to a goal ----
        System.out.println();
        System.out.println("3. ATTENTION (the spotlight: top-4 relevant to a goal)");
        System.out.println("--------------------------------------------------");
        Map<String, Hypervector> field = new HashMap<>();
        for (String w : sm.vocabulary()) field.put(w, sm.fingerprint(w));
        for (String goal : new String[]{"judgement", "heaven", "righteous"}) {
            if (sm.fingerprint(goal) == null) continue;
            StringBuilder sb = new StringBuilder();
            for (Attention.Hit h : Attention.topK(sm.fingerprint(goal), field, 5))
                if (!h.name().equals(goal)) sb.append(' ').append(h.name());
            System.out.printf("   goal '%s' ->%s%n", goal, sb);
        }

        // ---- dreaming: consolidate the map, then keep talking ----
        System.out.println();
        System.out.println("4. DREAMING (idle consolidation sharpens the map)");
        System.out.println("--------------------------------------------------");
        int[] ba = reactor.consolidate(4); // fold regions with < 4 words into nearest
        System.out.printf("   regions before=%d  substantive after=%d  (fragments folded in)%n", ba[0], ba[1]);
        System.out.printf("   you> the lord%n   cap> %s%n", reactor.generate(List.of("the", "lord"), 16));

        System.out.println();
        System.out.println("That is the loop: perceive -> project -> reason -> speak -> explain -> sleep.");
        System.out.println("Every step integer/bitwise, every choice inspectable.");
    }
}
