package com.geomind.hdc;

import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

/**
 * Organ 6/6 -- Local learning rule (the honest EqProp/feedback-alignment slot). True equilibrium
 * propagation needs a continuous energy-based net; Captain's discrete bit-vectors have no such weights,
 * so a faithful port does NOT apply (flagged honestly). The in-vision realization of local, no-backprop,
 * biologically-plausible learning is Captain's ACTIVE LEARNER: a novel word accumulates the bundled
 * fingerprints of its neighbours -- purely local, coincidence-driven (Hebbian), no gradient.
 *
 * <p>This demo MEASURES it: teach a nonsense word only in king/war contexts, then check it grounds
 * geometrically near king/war and far from an unrelated word -- learning a useful representation from
 * a handful of examples with zero backprop.</p>
 */
public final class LearnDemo {

    public static void main(String[] args) throws Exception {
        Path corpus = Path.of(args.length >= 1 ? args[0] : "corpus/library.txt");
        List<String> tokens = Tokenizer.tokenize(Files.readString(corpus, StandardCharsets.UTF_8));
        SemanticMemory sm = new SemanticMemory(2048, 20260521L, 2);
        sm.train(tokens, 8);
        SemanticReactor r = new SemanticReactor(sm);
        r.build(tokens, 0.58);

        String NEW = "florgle"; // a word the corpus has never seen
        System.out.println("==================================================");
        System.out.println(" ORGAN 6/6 LOCAL LEARNING -- Hebbian active-learner (no backprop)");
        System.out.println("==================================================");
        System.out.printf("   before teaching: '%s' known? %s%n", NEW, r.conceptSimilarity(NEW, "king") >= 0);

        // teach the novel word ONLY in king/war contexts (local Hebbian accumulation from neighbours)
        String[] lessons = {
            "the florgle ruled the kingdom and led his army",
            "a mighty florgle wore the crown and the king bowed",
            "the florgle and his knights rode to war and battle",
            "every florgle commands soldiers and wages war",
            "the florgle sat upon the throne beside the queen",
        };
        for (String s : lessons) r.respond(new ArrayList<>(List.of(s.split("\\s+"))), 5);

        double simKing  = r.conceptSimilarity(NEW, "king");
        double simWar   = r.conceptSimilarity(NEW, "war");
        double simArmy  = r.conceptSimilarity(NEW, "army");
        double simFish  = r.conceptSimilarity(NEW, "fish");
        double simWater = r.conceptSimilarity(NEW, "water");

        System.out.printf("%n   after 5 lessons (taught only near king/war):%n");
        System.out.printf("   sim(%s, king)  = %.3f%n", NEW, simKing);
        System.out.printf("   sim(%s, war)   = %.3f%n", NEW, simWar);
        System.out.printf("   sim(%s, army)  = %.3f%n", NEW, simArmy);
        System.out.printf("   sim(%s, fish)  = %.3f   (unrelated control)%n", NEW, simFish);
        System.out.printf("   sim(%s, water) = %.3f   (unrelated control)%n", NEW, simWater);

        double related = (simKing + simWar + simArmy) / 3.0;
        double control = (simFish + simWater) / 2.0;
        System.out.printf("%n   mean related %.3f vs mean control %.3f  ->  %s%n", related, control,
                related - control >= 0.05 ? "LEARNED: grounded near taught concept, no backprop" :
                related > control ? "weakly learned" : "did not ground");
    }
}
