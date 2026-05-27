package com.geomind.hdc;

import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * Measures whether emitting learned Re-Pair CHUNKS as intact units improves fluency over word-by-word
 * generation. Non-circular metric: attested-TRIGRAM rate (fraction of adjacent word-triples that occur
 * in the corpus) and mean longest attested run -- chunk-emission should produce longer coherent phrase
 * runs because chunk-internal triples are attested by construction. If it clearly wins, wire chunks
 * into generation; if not, leave chunks as a discovery only.
 */
public final class ChunkGenDemo {

    static final int MAX_RULES = 800, MIN_PAIR = 20;

    public static void main(String[] args) throws Exception {
        Path corpus = Path.of(args.length >= 1 ? args[0] : "corpus/library.txt");
        List<String> toks = Tokenizer.tokenize(Files.readString(corpus, StandardCharsets.UTF_8));
        Map<String,Integer> id = new HashMap<>(); List<String> vocab = new ArrayList<>();
        int[] seq = new int[toks.size()];
        for (int i = 0; i < toks.size(); i++) { String w = toks.get(i); Integer x = id.get(w); if (x==null){x=vocab.size(); id.put(w,x); vocab.add(w);} seq[i]=x; }
        int base = vocab.size();

        // corpus trigram + bigram sets for scoring / generation
        Set<Long> triSet = new HashSet<>();
        Map<Integer,Map<Integer,Integer>> wBi = new HashMap<>();
        for (int i = 0; i + 1 < seq.length; i++) wBi.computeIfAbsent(seq[i], k->new HashMap<>()).merge(seq[i+1],1,Integer::sum);
        for (int i = 0; i + 2 < seq.length; i++) triSet.add(tri(seq[i],seq[i+1],seq[i+2]));

        // Re-Pair -> chunk rules
        Map<Integer,int[]> rules = new HashMap<>(); int next = base; int[] s = seq.clone();
        for (int r = 0; r < MAX_RULES; r++) {
            HashMap<Long,Integer> pc = new HashMap<>();
            for (int i=0;i+1<s.length;i++) pc.merge(((long)s[i]<<32)|(s[i+1]&0xffffffffL),1,Integer::sum);
            long bk=0; int bc=0; for (Map.Entry<Long,Integer> e: pc.entrySet()) if (e.getValue()>bc){bc=e.getValue(); bk=e.getKey();}
            if (bc < MIN_PAIR) break;
            int a=(int)(bk>>32), b=(int)(bk&0xffffffffL), nid=next++;
            rules.put(nid, new int[]{a,b});
            int[] ns=new int[s.length]; int m=0;
            for (int i=0;i<s.length;){ if(i+1<s.length&&s[i]==a&&s[i+1]==b){ns[m++]=nid;i+=2;}else ns[m++]=s[i++];}
            s=java.util.Arrays.copyOf(ns,m);
        }
        // chunk-start map: firstWord -> the words of its longest learned chunk
        Map<Integer,int[]> chunkFrom = new HashMap<>();
        for (int rid : rules.keySet()) {
            List<Integer> words = new ArrayList<>(); expand(rid, rules, base, words);
            if (words.size() < 2) continue;
            int first = words.get(0);
            int[] cur = chunkFrom.get(first);
            if (cur == null || words.size() > cur.length) { int[] arr = new int[words.size()]; for(int i=0;i<arr.length;i++) arr[i]=words.get(i); chunkFrom.put(first, arr); }
        }

        int startWord = id.get(toks.get(0));
        List<Integer> wordGen = genWord(startWord, wBi, 200);
        List<Integer> chunkGen = genChunk(startWord, wBi, chunkFrom, 200);

        System.out.println("==================================================");
        System.out.println(" CHUNK-EMISSION vs WORD-BY-WORD generation");
        System.out.printf ("   %,d tokens, %d chunk rules, %d chunk-starts%n", toks.size(), rules.size(), chunkFrom.size());
        System.out.println("==================================================");
        report("word-by-word ", wordGen, triSet);
        report("chunk-emission", chunkGen, triSet);
        double w = triRate(wordGen, triSet), c = triRate(chunkGen, triSet);
        System.out.printf("%n   chunk-emission effect on attested-trigram rate: %+.1f points -> %s%n", c - w,
                c - w >= 3 ? "CHUNKS HELP -- wire chunk-emission into generation" : c - w > 0.5 ? "small help" : "no real gain");
        System.out.println("\n   chunk-emission sample: " + sample(chunkGen, vocab, 40));
    }

    private static List<Integer> genWord(int start, Map<Integer,Map<Integer,Integer>> wBi, int n) {
        List<Integer> out=new ArrayList<>(); out.add(start); Set<Long> usedBg=new HashSet<>();
        for (int i=0;i<n;i++){ int cur=out.get(out.size()-1); Map<Integer,Integer> nx=wBi.get(cur); if(nx==null)break;
            int best=-1,bc=-1; for(Map.Entry<Integer,Integer> e:nx.entrySet()){ long bg=((long)cur<<32)|(e.getKey()&0xffffffffL); if(!usedBg.contains(bg)&&e.getValue()>bc){bc=e.getValue();best=e.getKey();}}
            if(best<0){ best=argmax(nx); } out.add(best); usedBg.add(((long)cur<<32)|(best&0xffffffffL)); }
        return out;
    }
    private static List<Integer> genChunk(int start, Map<Integer,Map<Integer,Integer>> wBi, Map<Integer,int[]> chunkFrom, int n) {
        List<Integer> out=new ArrayList<>(); out.add(start); Set<Long> usedBg=new HashSet<>();
        Set<Integer> usedChunk=new HashSet<>();   // chunk-level refractory: don't re-emit the same chunk (no looping)
        while (out.size()<n){ int cur=out.get(out.size()-1);
            int[] ch=chunkFrom.get(cur);
            if(ch!=null && ch.length>=2 && !usedChunk.contains(cur)){ usedChunk.add(cur); for(int i=1;i<ch.length;i++) out.add(ch[i]); continue; } // emit chunk tail once
            Map<Integer,Integer> nx=wBi.get(cur); if(nx==null)break;
            int best=-1,bc=-1; for(Map.Entry<Integer,Integer> e:nx.entrySet()){ long bg=((long)cur<<32)|(e.getKey()&0xffffffffL); if(!usedBg.contains(bg)&&e.getValue()>bc){bc=e.getValue();best=e.getKey();}}
            if(best<0) best=argmax(nx); out.add(best); usedBg.add(((long)cur<<32)|(best&0xffffffffL));
        }
        return out;
    }
    private static void expand(int x, Map<Integer,int[]> rules, int base, List<Integer> out){ if(x<base){out.add(x);return;} int[] r=rules.get(x); expand(r[0],rules,base,out); expand(r[1],rules,base,out); }
    private static void report(String name, List<Integer> g, Set<Long> tri){ System.out.printf("   %s: %,d words, attested-trigram rate %5.1f%%%n", name, g.size(), triRate(g,tri)); }
    private static double triRate(List<Integer> g, Set<Long> tri){ if(g.size()<3) return 0; int a=0,t=0; for(int i=0;i+2<g.size();i++){t++; if(tri.contains(tri(g.get(i),g.get(i+1),g.get(i+2))))a++;} return 100.0*a/t; }
    private static long tri(int a,int b,int c){ return (((long)a*1000003L+b)*1000003L+c); }
    private static int argmax(Map<Integer,Integer> d){ int b=-1,bc=-1; for(Map.Entry<Integer,Integer> e:d.entrySet()) if(e.getValue()>bc){bc=e.getValue();b=e.getKey();} return b; }
    private static String sample(List<Integer> g, List<String> vocab, int n){ StringBuilder sb=new StringBuilder(); for(int i=0;i<Math.min(n,g.size());i++) sb.append(vocab.get(g.get(i))).append(' '); return sb.toString().trim(); }
}
