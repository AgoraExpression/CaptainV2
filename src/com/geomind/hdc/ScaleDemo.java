package com.geomind.hdc;

import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

/**
 * Corpus scale-run. Trains the reactor on a (larger) corpus and reports the topography it learns
 * plus how it deliberates across a battery of distinct topics. Run with a path arg, else defaults to
 * corpus/library_plus.txt (library + pre-1500s Middle-English dictionary).
 *
 * <p>Honest about cost: training is single-thread integer work over the whole corpus, so this is the
 * slow part on a low-end CPU. The point is to see whether a bigger, more archaic vocabulary keeps the
 * settling topic-sensitive (no return of the universal sink) and what new regions emerge.</p>
 */
public final class ScaleDemo {

    public static void main(String[] args) throws Exception {
        Path corpus = Path.of(args.length >= 1 ? args[0] : "corpus/library_plus.txt");
        System.out.println("==================================================");
        System.out.println(" CORPUS SCALE-RUN");
        System.out.println("   corpus: " + corpus);
        System.out.println("==================================================");

        long t0 = System.currentTimeMillis();
        List<String> tokens = Tokenizer.tokenize(Files.readString(corpus, StandardCharsets.UTF_8));
        System.out.printf("   tokens: %,d%n", tokens.size());

        SemanticMemory sm = new SemanticMemory(2048, 20260521L, 2);
        sm.train(tokens, 8);
        long t1 = System.currentTimeMillis();
        System.out.printf("   kept vocabulary (freq>=8): %,d   [train %.1fs]%n", sm.vocabulary().size(), (t1 - t0) / 1000.0);

        SemanticReactor r = new SemanticReactor(sm);
        r.build(tokens, 0.58);
        long t2 = System.currentTimeMillis();
        System.out.printf("   regions (after coalesce): %d   [build %.1fs]%n%n", r.regionCount(), (t2 - t1) / 1000.0);

        // Topic battery: do distinct topics settle on distinct regions (sink stays dead)?
        String[][] topics = {
            {"battle", "war", "sword", "knights", "fought"},
            {"soul", "virtue", "wisdom", "mind", "reason"},
            {"death", "grave", "mortal", "perish", "dust"},
            {"sea", "storm", "ship", "waves", "wind"},
            {"king", "throne", "crown", "realm", "rule"},
            {"god", "heaven", "holy", "prayer", "faith"},
            {"love", "heart", "fair", "sweet", "desire"},
            {"law", "right", "judge", "oath", "doom"},
        };
        System.out.println("TOPIC BATTERY  (does each topic settle on its own region?):");
        java.util.Map<Integer,Integer> hits = new java.util.HashMap<>();
        for (String[] t : topics) {
            r.resetField(); // independent probe: don't let the previous topic's field bleed in
            String reply = r.respond(new ArrayList<>(List.of(t)), 22);
            int reg = r.lastSettledRegion();
            hits.merge(reg, 1, Integer::sum);
            List<String> w = r.wordsIn(reg);
            String members = w.isEmpty() ? "(empty)" : String.join(", ", w.subList(0, Math.min(5, w.size())));
            System.out.printf("   %-26s -> region %-3d {%s}  surprise %.2f, %d iters%n",
                    String.join("/", t), reg, members, r.lastSurprise(), r.lastIters());
            if (reply != null) {
                String snip = reply.length() > 90 ? reply.substring(0, 90) + "..." : reply;
                System.out.println("        \"" + snip + "\"");
            }
        }
        long distinct = hits.keySet().size();
        System.out.printf("%n   distinct regions hit: %d of %d topics  (sink check: %s)%n",
                distinct, topics.length, distinct >= topics.length - 2 ? "PASS -- no universal sink" : "WATCH -- topics collapsing");

        // A few archaic dictionary words: did the bigger corpus actually teach them?
        System.out.println();
        System.out.println("ARCHAIC VOCABULARY  (did the ME dictionary register?):");
        for (String w : new String[]{"biheste", "doom", "wight", "thrall", "sooth", "fey", "lich", "rede"}) {
            int reg = r.regionOf(w);
            System.out.printf("   %-10s freq=%-4d region=%s%n", w, sm.frequency(w), reg < 0 ? "(unknown)" : String.valueOf(reg));
        }
    }
}
