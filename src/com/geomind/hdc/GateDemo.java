package com.geomind.hdc;

import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Set;

/**
 * Measures whether the grammar organ's POS-legality gate actually makes generation more grammatical.
 * Non-circular metric: the gate constrains CLASS transitions, so we score WORD-level attestation --
 * the fraction of adjacent generated word pairs that actually occur in the corpus (a grammaticality
 * proxy the gate does not directly optimize). Same prompts, gate ON vs OFF; if ON is higher, the gate
 * earns its keep (and boot cost / persistence). If equal, it's redundant with trigram fluency -> unwire.
 */
public final class GateDemo {

    public static void main(String[] args) throws Exception {
        Path corpus = Path.of(args.length >= 1 ? args[0] : "corpus/library.txt");
        List<String> toks = Tokenizer.tokenize(Files.readString(corpus, StandardCharsets.UTF_8));
        SemanticMemory sm = new SemanticMemory(2048, 20260521L, 2);
        sm.train(toks, 8);
        SemanticReactor r = new SemanticReactor(sm);
        r.build(toks, 0.58);
        r.enableSyntax(toks);

        Set<String> big = new HashSet<>();
        for (int i = 0; i + 1 < toks.size(); i++) big.add(toks.get(i) + "|" + toks.get(i + 1));

        String[] prompts = {
            "tell me of knights and battle", "what is the soul", "the king and his army",
            "death and the grave", "the sea and the storm", "god and heaven",
            "love and the heart", "law and judgement", "wisdom and virtue", "the round table"
        };

        System.out.println("==================================================");
        System.out.println(" GRAMMAR GATE -- does it raise generated grammaticality?");
        System.out.printf ("   corpus: %s, %d syntactic classes%n", corpus, r.syntaxClassCount());
        System.out.println("==================================================");

        double on = run(r, true, prompts, big);
        double off = run(r, false, prompts, big);
        System.out.printf("   attested word-bigram rate  gate ON:  %5.2f%%%n", on);
        System.out.printf("   attested word-bigram rate  gate OFF: %5.2f%%%n", off);
        System.out.printf("%n   gate effect: %+.2f points -> %s%n", on - off,
                on - off >= 1.0 ? "GATE HELPS -- keep + persist + fully wire" :
                on - off > 0.2 ? "small help" : "redundant with trigram fluency -> unwire honestly");
    }

    private static double run(SemanticReactor r, boolean gate, String[] prompts, Set<String> big) {
        r.setSyntaxGate(gate);
        long attested = 0, pairs = 0;
        for (String p : prompts) {
            r.resetField();
            String reply = r.respond(new ArrayList<>(List.of(p.split("\\s+"))), 60);
            if (reply == null) continue;
            String[] w = reply.split("\\s+");
            for (int i = 0; i + 1 < w.length; i++) { pairs++; if (big.contains(w[i] + "|" + w[i + 1])) attested++; }
        }
        return pairs == 0 ? 0 : 100.0 * attested / pairs;
    }
}
