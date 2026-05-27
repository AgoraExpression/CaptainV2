package com.geomind.hdc;

import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

/**
 * The attention control loop in motion: surprise directs what to think about next. Trains the reactor,
 * then runs a self-directed train of thought from several seeds and prints the chain of regions with
 * the move (GROUND / ASSOCIATE / STOP) chosen by surprise at each step.
 */
public final class ThinkDemo {

    public static void main(String[] args) throws Exception {
        Path corpus = Path.of(args.length >= 1 ? args[0] : "corpus/library.txt");
        System.out.println("==================================================");
        System.out.println(" ATTENTION CONTROL LOOP  -- surprise directs the next thought");
        System.out.println("   corpus: " + corpus);
        System.out.println("==================================================");

        List<String> tokens = Tokenizer.tokenize(Files.readString(corpus, StandardCharsets.UTF_8));
        SemanticMemory sm = new SemanticMemory(2048, 20260521L, 2);
        sm.train(tokens, 8);
        SemanticReactor r = new SemanticReactor(sm);
        r.build(tokens, 0.58);
        System.out.printf("   trained: %,d tokens, %,d vocab, %d regions%n%n",
                tokens.size(), sm.vocabulary().size(), r.regionCount());

        String[][] seeds = {
            {"king", "war"},
            {"soul", "death"},
            {"sea", "storm"},
            {"love", "heart"},
            {"god", "heaven"},
        };
        for (String[] seed : seeds) {
            System.out.println("THINK about: " + String.join(" + ", seed));
            List<SemanticReactor.Thought> trace = r.think(new ArrayList<>(List.of(seed)), 6);
            int step = 1;
            for (SemanticReactor.Thought t : trace) {
                System.out.printf("   %d. region %-3d {%s}  surprise %.2f (%d iters)  -> %s%n",
                        step++, t.region(), String.join(", ", t.words()), t.surprise(), t.iters(), t.move());
            }
            System.out.println();
        }
        System.out.println("Each chain is self-directed: high surprise grounds toward sense, middling");
        System.out.println("surprise associates to the next learned idea, low surprise stops. No script.");
    }
}
