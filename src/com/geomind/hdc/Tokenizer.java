package com.geomind.hdc;

import java.util.ArrayList;
import java.util.List;

/** Splits raw text into lowercase word tokens. Deliberately simple and dependency-free. */
public final class Tokenizer {

    private Tokenizer() {}

    /**
     * @return lowercase word tokens. Punctuation is dropped, and so is junk that pollutes the
     * geometry: pure-number tokens (verse markers like "37") and stray single characters left by
     * possessives ("world's" -> "world","s") -- except the real one-letter words "a" and "i".
     */
    public static List<String> tokenize(String text) {
        List<String> out = new ArrayList<>();
        StringBuilder cur = new StringBuilder();
        for (int i = 0; i < text.length(); i++) {
            char c = Character.toLowerCase(text.charAt(i));
            if (Character.isLetterOrDigit(c)) {
                cur.append(c);
            } else if (cur.length() > 0) {
                emit(out, cur.toString());
                cur.setLength(0);
            }
        }
        if (cur.length() > 0) emit(out, cur.toString());
        return out;
    }

    private static void emit(List<String> out, String tok) {
        if (tok.length() == 1 && !tok.equals("a") && !tok.equals("i")) return; // stray single chars
        boolean allDigits = true;
        for (int k = 0; k < tok.length(); k++) if (!Character.isDigit(tok.charAt(k))) { allDigits = false; break; }
        if (allDigits) return; // verse numbers / page numbers
        out.add(tok);
    }
}
