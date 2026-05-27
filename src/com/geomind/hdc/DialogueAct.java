package com.geomind.hdc;

import java.util.List;
import java.util.Set;

/**
 * The dialogue-act organ (speech-act theory, Searle/Austin) &mdash; the smallest real fix to "Captain
 * continues instead of answering." It classifies an utterance's act and lets the generator respond
 * with the <i>complementary</i> act (the adjacency pair: question&rarr;answer): for a question, the
 * reply is steered onto the asked-about <b>topic</b> as a declarative, rather than echoing the
 * interrogative scaffolding. Pure lexical/geometric &mdash; no stored canned replies.
 */
public final class DialogueAct {

    public enum Act { QUESTION, GREETING, STATEMENT }

    private static final Set<String> WH =
            Set.of("what", "who", "whom", "whose", "where", "when", "why", "how", "which");
    private static final Set<String> AUX =
            Set.of("do", "does", "did", "is", "are", "am", "was", "were", "can", "could",
                   "will", "would", "shall", "should", "have", "has", "had", "may", "might");
    private static final Set<String> GREET =
            Set.of("hi", "hey", "hello", "greetings", "yo", "hallo", "hail");
    /** Interrogative scaffolding + the commonest glue; dropped when seeding an answer. */
    private static final Set<String> SCAFFOLD =
            Set.of("what", "who", "whom", "whose", "where", "when", "why", "how", "which",
                   "do", "does", "did", "is", "are", "am", "was", "were", "can", "could",
                   "will", "would", "shall", "should", "the", "a", "an", "of", "to", "you", "your", "me", "my", "i");

    public static Act classify(List<String> tokens) {
        if (tokens.isEmpty()) return Act.STATEMENT;
        String first = tokens.get(0);
        if (GREET.contains(first)) return Act.GREETING;
        if (WH.contains(first) || AUX.contains(first)) return Act.QUESTION;
        // a wh-word anywhere in a short utterance also reads as a question ("tell me what...")
        for (String t : tokens) if (WH.contains(t)) return Act.QUESTION;
        return Act.STATEMENT;
    }

    /** True for interrogative/glue words that an answer should be seeded AROUND, not echo. */
    public static boolean isScaffold(String w) { return SCAFFOLD.contains(w); }

    /** True only for genuine interrogatives (wh-words / auxiliaries) -- a real answer must not start
     *  with one (that would be echoing the question). Determiners like "the" are fine answer openers. */
    public static boolean isInterrogative(String w) { return WH.contains(w) || AUX.contains(w); }
}
