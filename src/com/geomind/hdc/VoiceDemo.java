package com.geomind.hdc;

import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

/**
 * Hear Captain's voice after training on a given corpus. Disposable harness: train, then put a few
 * conversational prompts through respond() and print the replies. Default corpus: the chat log.
 */
public final class VoiceDemo {

    public static void main(String[] args) throws Exception {
        Path corpus = Path.of(args.length >= 1 ? args[0] : "corpus/chatlog.txt");
        List<String> tokens = Tokenizer.tokenize(Files.readString(corpus, StandardCharsets.UTF_8));
        SemanticMemory sm = new SemanticMemory(2048, 20260521L, 2);
        sm.train(tokens, 8);
        SemanticReactor r = new SemanticReactor(sm);
        r.build(tokens, 0.58);
        System.out.printf("trained on %s : %,d tokens, %,d vocab, %d regions%n%n",
                corpus, tokens.size(), sm.vocabulary().size(), r.regionCount());

        String[] prompts = {
            "hey how are you doing today",
            "do you have a name",
            "what do you think about",
            "tell me about the central sink",
            "the corpus and the geometry",
            "are we being too fundamental",
            "what can a cpu really do",
            "captain the voice and the field",
        };
        for (String p : prompts) {
            r.resetField();
            String reply = r.respond(new ArrayList<>(List.of(p.split("\\s+"))), 40);
            System.out.println("you> " + p);
            System.out.println("cap> " + prettify(reply == null ? "(abstains -- nothing to ground on)" : reply));
            System.out.println();
        }
    }

    private static String prettify(String raw) {
        String[] w = raw.split("\\s+");
        StringBuilder sb = new StringBuilder();
        boolean capNext = true; int since = 0;
        for (int i = 0; i < w.length; i++) {
            String t = w[i];
            if (t.equals("i")) t = "I";
            if (capNext && !t.isEmpty()) { t = Character.toUpperCase(t.charAt(0)) + t.substring(1); capNext = false; }
            if (i > 0) sb.append(' ');
            sb.append(t);
            if (++since >= 12 && i < w.length - 1) { sb.append('.'); capNext = true; since = 0; }
        }
        return sb.append('.').toString();
    }
}
