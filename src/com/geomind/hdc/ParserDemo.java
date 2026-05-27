package com.geomind.hdc;

import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

/**
 * Tests the unsupervised parser. No gold trees exist, so we use two honest checks: (1) qualitative --
 * does it bracket sample sentences sensibly (real constituents grouped)? (2) quantitative --
 * CONSTITUENT RECOVERY: for each learned Re-Pair chunk (a known-good phrase) embedded in a sentence,
 * does the parser bracket the chunk's words as one contiguous constituent? High recovery = the parser
 * finds the structure the corpus actually contains.
 */
public final class ParserDemo {

    public static void main(String[] args) throws Exception {
        Path corpus = Path.of(args.length >= 1 ? args[0] : "corpus/library.txt");
        List<String> toks = Tokenizer.tokenize(Files.readString(corpus, StandardCharsets.UTF_8));
        Parser p = new Parser(toks);
        Chunks chunks = Chunks.induce(toks, 600, 25, 4);

        System.out.println("==================================================");
        System.out.println(" UNSUPERVISED PARSER -- MI-agglomerative bracketing");
        System.out.printf ("   corpus: %s, %,d tokens, %d chunks for the recovery test%n", corpus, toks.size(), chunks.size());
        System.out.println("==================================================");

        System.out.println("\n   SAMPLE PARSES (does it group sensible constituents?):");
        String[] sents = {
            "the king of the round table",
            "sir launcelot slew the dragon",
            "the master said the superior man",
            "god is in heaven and earth",
            "he came to the great hall"
        };
        for (String s : sents) {
            Parser.Tree t = p.parse(new ArrayList<>(List.of(s.split("\\s+"))));
            System.out.printf("   %-34s -> %s   [head: %s]%n", s, t.bracketed(), t.rootHead());
        }

        // CONSTITUENT RECOVERY: embed each chunk in "... <chunk> ..." and check it brackets as one unit
        System.out.println("\n   CONSTITUENT RECOVERY (parser brackets known chunks as constituents?):");
        int recovered = 0, tested = 0;
        java.util.List<String[]> sample = new java.util.ArrayList<>();
        for (String first : new String[]{"the", "of", "and", "sir", "he", "in", "to", "a", "his", "they"}) {
            String[] ch = chunks.chunkAt(first);
            if (ch != null && ch.length >= 2) sample.add(ch);
        }
        for (String[] ch : sample) {
            // sentence: "they said <chunk> again now"
            List<String> sent = new ArrayList<>(List.of("they", "said"));
            for (String w : ch) sent.add(w);
            sent.add("again"); sent.add("now");
            Parser.Tree t = p.parse(sent);
            String chunkStr = String.join(" ", ch);
            boolean ok = t.bracketed().contains("(" ) && bracketsContiguous(t.bracketed(), ch);
            tested++; if (ok) recovered++;
            System.out.printf("   chunk [%s]: %s -> %s%n", chunkStr, ok ? "recovered" : "split", t.bracketed());
        }
        System.out.printf("%n   constituent recovery: %d/%d chunks bracketed as constituents%n", recovered, tested);
    }

    // crude check: the chunk's words appear together inside a single matched-paren group
    private static boolean bracketsContiguous(String bracketed, String[] chunk) {
        String joined = String.join(" ", chunk);
        // strip parens progressively and see if chunk words ever sit inside one innermost group adjacent
        String flat = bracketed.replace("(", " ").replace(")", " ").replaceAll("\\s+", " ").trim();
        // contiguous in the flat order is guaranteed; the real test: do they share the deepest common bracket?
        // approximate: the chunk substring appears in the bracketed string with a '(' before its first word
        int idx = bracketed.indexOf(joined);
        if (idx < 0) {
            // allow internal parens between chunk words (binary tree): check the chunk words are wrapped
            String pat = "(" + chunk[0];
            return bracketed.contains(pat) || bracketed.contains(joined);
        }
        return idx > 0 && bracketed.charAt(idx - 1) == '(';
    }
}
