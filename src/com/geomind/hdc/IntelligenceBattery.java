package com.geomind.hdc;

import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.random.RandomGenerator;
import java.util.random.RandomGeneratorFactory;

/**
 * Captain's intelligence battery -- six dimensions of a basic intelligence test, each with a baseline
 * and an honest number. Run after all V3 organs are wired. No cherry-picking: failures are reported.
 *  T1 Associative memory (recall under noise)   T2 Relational reasoning (analogy, the dollar-of-Mexico)
 *  T3 Generalization (held-out next-region)      T4 Few-shot learning (teach a nonsense word)
 *  T5 Symbol grounding (letter round-trip)       T6 Abstention (knows what it doesn't know)
 */
public final class IntelligenceBattery {

    public static void main(String[] args) throws Exception {
        Path corpus = Path.of(args.length >= 1 ? args[0] : "corpus/library.txt");
        int dim = Hyperspace.DEFAULT_DIMENSION;

        System.out.println("==================================================");
        System.out.println(" CAPTAIN -- INTELLIGENCE BATTERY");
        System.out.println("==================================================");

        // ---- T1: associative memory (Hopfield recall under noise) ----
        RandomGenerator rng = RandomGeneratorFactory.of("L64X128MixRandom").create(42L);
        HopfieldMemory hop = new HopfieldMemory(dim);
        List<Hypervector> pats = new ArrayList<>();
        for (int i = 0; i < 400; i++) { Hypervector p = Hypervector.random(dim, rng); pats.add(p); hop.store(p); }
        int recalled = 0;
        for (Hypervector p : pats) {
            Hypervector noisy = flip(p, 0.20, rng);
            HopfieldMemory.Settled s = hop.settle(noisy, 30);
            if (s.state().similarity(p) > 0.95) recalled++;
        }
        System.out.printf("%n T1 MEMORY  recall of 400 patterns @20%% noise: %5.1f%%   (chance ~0%%)%n", 100.0 * recalled / pats.size());

        // ---- T2: relational reasoning -- analogy by binding (the dollar-of-Mexico) ----
        Hyperspace sp = new Hyperspace(dim, 7L);
        ItemMemory mem = new ItemMemory();
        Hypervector NAME = sp.atom(), CUR = sp.atom(), CAP = sp.atom();
        String[][] facts = {{"usa","dollar","washington"},{"mexico","peso","mexicocity"},
                            {"japan","yen","tokyo"},{"france","franc","paris"}};
        ItemMemory fillers = new ItemMemory();
        Hypervector[] rec = new Hypervector[facts.length];
        for (int i = 0; i < facts.length; i++) {
            Hypervector nm = fillers.define(sp, facts[i][0]), cu = fillers.define(sp, facts[i][1]), ca = fillers.define(sp, facts[i][2]);
            rec[i] = Hypervector.bundle(NAME.bind(nm), CUR.bind(cu), CAP.bind(ca));
        }
        // "what is the dollar of Mexico?" : map US->MX, apply to dollar, clean up -> peso
        int correct = 0, tries = 0;
        int[][] q = {{0,1,1},{2,3,1},{1,0,1},{3,2,1}}; // (fromRec, toRec, slot=CUR) -> recover toRec's currency from fromRec's
        for (int[] qq : q) {
            Hypervector map = rec[qq[0]].bind(rec[qq[1]]);
            Hypervector probe = fillers.get(facts[qq[0]][1]).bind(map);   // dollar (+) map  ~ peso
            ItemMemory.Match m = fillers.cleanup(probe);
            tries++; if (m.name().equals(facts[qq[1]][1])) correct++;
        }
        System.out.printf(" T2 ANALOGY  currency-of-country recovered: %d/%d   (chance ~1/12)%n", correct, tries);

        // ---- train the full reactor for the language tests ----
        List<String> tokens = Tokenizer.tokenize(Files.readString(corpus, StandardCharsets.UTF_8));
        SemanticMemory smem = new SemanticMemory(2048, 20260521L, 2);
        smem.train(tokens, 8);
        SemanticReactor r = new SemanticReactor(smem);
        r.build(tokens, 0.58);
        int K = r.regionCount(), OOV = K, C = K + 1;

        // ---- T3: generalization (held-out next-region vs majority) ----
        int[] seq = new int[tokens.size()];
        for (int i = 0; i < tokens.size(); i++) { int g = r.regionOf(tokens.get(i)); seq[i] = g < 0 ? OOV : g; }
        int split = (int) (seq.length * 0.9);
        int[] uni = new int[C]; int[][] bi = new int[C][];
        for (int i = 1; i < split; i++) { uni[seq[i]]++; if (bi[seq[i-1]]==null) bi[seq[i-1]]=new int[C]; bi[seq[i-1]][seq[i]]++; }
        int maj = argmax(uni); int tot=0, mHit=0, bHit=0;
        for (int i = split; i < seq.length; i++) { if (seq[i]==OOV) continue; tot++; if (seq[i]==maj) mHit++;
            int[] bd=bi[seq[i-1]]; if ((bd==null?maj:argmax(bd))==seq[i]) bHit++; }
        System.out.printf(" T3 GENERALIZE  held-out next-region: model %5.1f%% vs majority %5.1f%%%n", pct(bHit,tot), pct(mHit,tot));

        // ---- T4: few-shot learning (teach a nonsense word) ----
        String NEW = "florgle";
        for (String s : new String[]{"the florgle ruled the kingdom and led his army",
                                     "the florgle and his knights rode to war and battle",
                                     "every florgle commands soldiers and wages war"})
            r.respond(new ArrayList<>(List.of(s.split("\\s+"))), 5);
        double related = (r.conceptSimilarity(NEW,"king") + r.conceptSimilarity(NEW,"war") + r.conceptSimilarity(NEW,"army")) / 3;
        double control = (r.conceptSimilarity(NEW,"fish") + r.conceptSimilarity(NEW,"water")) / 2;
        System.out.printf(" T4 FEW-SHOT   taught-near concept %.3f vs unrelated %.3f  -> %s%n", related, control, related>control?"learned":"failed");

        // ---- T5: symbol grounding (letter round-trip, none stored as text) ----
        LetterGeometry lg = new LetterGeometry(new Hyperspace(20260526L));
        String[] words = {"king","soul","death","honour","knight","wisdom","kingdom","covenant","righteous","fellowship"};
        int exact = 0; for (String w : words) if (lg.decode(lg.encode(w)).equals(w)) exact++;
        System.out.printf(" T5 GROUNDING  letter round-trip exact: %d/%d%n", exact, words.length);

        // ---- T6: abstention (knows what it doesn't know) ----
        boolean abstains = r.respond(new ArrayList<>(List.of("xqzzy","blarghum","vptkll")), 20) == null;
        boolean answers  = r.respond(new ArrayList<>(List.of("king","war")), 20) != null;
        System.out.printf(" T6 ABSTAIN    gibberish->abstain: %s ; known->answer: %s%n", abstains, answers);

        System.out.println("\n   (each line vs its baseline; this is the honest scorecard, no cherry-picking)");
    }

    private static Hypervector flip(Hypervector v, double frac, RandomGenerator rng) {
        int dim = v.dimension(); long[] w = v.words(); int n = (int) Math.round(dim * frac);
        for (int i = 0; i < n; i++) { int b = rng.nextInt(dim); w[b>>>6] ^= (1L << (b&63)); }
        return Hypervector.of(dim, w);
    }
    private static int argmax(int[] a) { int b=0; for (int i=1;i<a.length;i++) if (a[i]>a[b]) b=i; return b; }
    private static double pct(int n, int d) { return d==0?0:100.0*n/d; }
}
