package com.geomind.hdc;

import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;

/**
 * Exercises the {@link SemanticReactor}: learned regions, the conductor's held-out skill at naming
 * the next region (vs a majority baseline), and constraint-clamped generation that can explain why.
 */
public final class SemanticReactorDemo {

    public static void main(String[] args) throws Exception {
        int dim = 2048;
        long seed = 20260521L;
        List<String> all = Tokenizer.tokenize(
                Files.readString(Path.of("corpus", "enoch.txt"), StandardCharsets.UTF_8));
        int split = (int) (all.size() * 0.9);
        List<String> train = all.subList(0, split);
        List<String> test = all.subList(split, all.size());

        System.out.println("==================================================");
        System.out.println(" SEMANTIC REACTOR  -- the Crystal conducts (clamp generation)");
        System.out.printf ("   train=%,d  test=%,d tokens  dim=%d%n", train.size(), test.size(), dim);
        System.out.println("==================================================");

        SemanticMemory sm = new SemanticMemory(dim, seed, 2);
        sm.train(train, 8);
        SemanticReactor reactor = new SemanticReactor(sm);
        reactor.build(train, 0.58);
        System.out.printf("   kept vocab=%,d   property regions discovered=%d%n",
                sm.vocabulary().size(), reactor.regionCount());

        // a few example regions
        System.out.println();
        System.out.println("   sample property regions (words sharing usage-geometry):");
        for (int r = 0, shown = 0; r < reactor.regionCount() && shown < 5; r++) {
            List<String> w = reactor.wordsIn(r);
            if (w.size() < 3) continue;
            System.out.printf("     region %-3d: %s%n", r,
                    String.join(", ", w.subList(0, Math.min(8, w.size()))));
            shown++;
        }

        // held-out: does the region-transition prior beat guessing the majority region?
        double[] acc = reactor.evaluate(test);
        System.out.println();
        System.out.printf("   held-out next-region:  top-1 %.1f%%   top-3 %.1f%%   vs majority %.1f%%%n",
                100 * acc[0], 100 * acc[1], 100 * acc[2]);

        // clamp generation + why
        System.out.println();
        System.out.println("   constraint-clamped generation (logic sets region, fluency polishes):");
        String[][] seeds = {{"and", "it", "came", "to", "pass"}, {"the", "lord"}, {"in", "those", "days"}};
        for (String[] s : seeds) {
            System.out.printf("     '%s' -> %s%n", String.join(" ", s),
                    reactor.generate(List.of(s), 14));
        }

        System.out.println();
        System.out.println("   why did it choose that? (interpretable conductor)");
        System.out.println("     " + reactor.explain("came", "it"));
        System.out.println("     " + reactor.explain("lord", "the"));

        System.out.println();
        System.out.println("Read-out: generation is now a constraint-satisfaction problem -- the Crystal");
        System.out.println("names the region the next word must occupy, the lexicon is clamped to it,");
        System.out.println("and the choice is explainable. Logic first, fluency second.");
    }
}
