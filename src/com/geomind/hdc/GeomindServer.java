package com.geomind.hdc;

import com.sun.net.httpserver.HttpExchange;
import com.sun.net.httpserver.HttpServer;

import java.io.IOException;
import java.io.OutputStream;
import java.net.InetAddress;
import java.net.InetSocketAddress;
import java.net.NetworkInterface;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Enumeration;

/**
 * A dependency-free local web interface for a {@link Brain}, using the JDK's built-in
 * {@code com.sun.net.httpserver}. The compute engine stays on the CPU doing vector
 * geometry; the browser does all rendering. Binds to every interface so you can talk to it
 * from your phone on the same WiFi.
 *
 * <p>Routes: {@code GET /} serves the chat page; {@code POST /api/chat} takes a line of
 * text (or a {@code :command}) and returns the brain's reply as plain text.</p>
 */
public final class GeomindServer {

    private final Brain brain;
    private final Path brainFile;
    private volatile SemanticReactor reactor; // constraint-satisfaction voice; null until trained (set on another thread)

    private GeomindServer(Brain brain, Path brainFile) {
        this.brain = brain;
        this.brainFile = brainFile;
    }

    public static void main(String[] args) throws IOException {
        int port = args.length >= 1 ? Integer.parseInt(args[0]) : 8088;
        Path brainFile = args.length >= 2 ? Path.of(args[1])
                : Path.of(System.getProperty("user.home"), "geomind", "brain.bin");

        Brain brain = Files.exists(brainFile) ? Brain.load(brainFile)
                : new Brain(Hyperspace.DEFAULT_DIMENSION, 20260520L);
        GeomindServer app = new GeomindServer(brain, brainFile);

        // Bind the IPv4 wildcard (0.0.0.0) and START FIRST so the page is reachable immediately,
        // even while cap's reactor is still training (which takes ~15-30s on a big corpus).
        HttpServer server = HttpServer.create(new InetSocketAddress("0.0.0.0", port), 0);
        server.createContext("/", app::servePage);
        server.createContext("/api/chat", app::handleChat);
        server.setExecutor(null); // default executor; Brain access is synchronized
        server.start();

        Runtime.getRuntime().addShutdownHook(new Thread(() -> {
            try {
                synchronized (brain) { brain.save(brainFile); }
                System.out.println("\nSaved brain. Bye.");
            } catch (IOException ignored) { }
        }));

        System.out.println("Captain is up (page is live now).");
        System.out.println("  this machine : http://localhost:" + port + "/");
        for (String ip : lanAddresses()) {
            System.out.println("  on your WiFi : http://" + ip + ":" + port + "/   (open this on your phone)");
        }
        System.out.println("  brain        : " + brainFile);
        System.out.println("  " + brain.stats());

        // Now train cap's reactor; the page is already serving, so chat warms up after this.
        System.out.println("  warming up cap's reactor (give it ~15-30s before chatting)...");
        Path corpus = Files.exists(Path.of("corpus", "library.txt"))
                ? Path.of("corpus", "library.txt") : Path.of("corpus", "enoch.txt");
        app.trainReactor(corpus);
        System.out.println(app.reactor != null
                ? "  reactor      : " + app.reactor.regionCount() + " property regions (cap is ready)"
                : "  reactor      : n-gram only (no corpus found)");
        System.out.println("Ctrl-C to stop (it saves on the way out).");
    }

    /** Build the constraint-satisfaction voice from a corpus, if one is available. */
    private void trainReactor(Path corpus) {
        try {
            if (!Files.exists(corpus)) return;
            var tokens = Tokenizer.tokenize(Files.readString(corpus, StandardCharsets.UTF_8));
            SemanticMemory sm = new SemanticMemory(2048, 20260521L, 2);
            sm.train(tokens, 8);
            SemanticReactor r = new SemanticReactor(sm);
            r.build(tokens, 0.58); // cluster, then coalesce internally -> coherent regions
            r.loadLearned(learnedFile()); // restore conversation-taught concepts from last session
            this.reactor = r;
        } catch (Exception ignored) { /* fall back to the n-gram brain */ }
    }

    /** A reply via constraint generation, grounded in the input via attention; abstains honestly. */
    private String reactorReply(String input) {
        var toks = Tokenizer.tokenize(input);
        String r = reactor.respond(toks, 60); // longer replies -- not capped short
        reactor.saveLearned(learnedFile()); // persist after every turn so learning survives a hard stop
        return (r == null || r.isBlank())
                ? "I don't have anything to ground that in yet -- tell me about it and I'll learn."
                : prettify(r);
    }

    /**
     * Surface realization: shape the raw word-order into something that READS like written prose --
     * capitalize sentence starts, fix lone "i", and break into sentences with periods. Cosmetic
     * (the grammar underneath is still the geometry's word-order), but it makes the reply composed.
     */
    private static String prettify(String raw) {
        String[] w = raw.split("\\s+");
        if (w.length == 0) return raw;
        StringBuilder sb = new StringBuilder();
        boolean capNext = true; int sinceBreak = 0;
        for (int i = 0; i < w.length; i++) {
            String t = w[i];
            if (t.equals("i")) t = "I";
            if (capNext && !t.isEmpty()) { t = Character.toUpperCase(t.charAt(0)) + t.substring(1); capNext = false; }
            if (i > 0) sb.append(' ');
            sb.append(t);
            if (++sinceBreak >= 12 && i < w.length - 1) { sb.append('.'); capNext = true; sinceBreak = 0; }
        }
        return sb.append('.').toString();
    }

    private static Path learnedFile() { return Path.of("corpus", "learned.bin"); }

    private void servePage(HttpExchange ex) throws IOException {
        if (!ex.getRequestURI().getPath().equals("/")) {
            send(ex, 404, "not found");
            return;
        }
        byte[] page = PAGE.getBytes(StandardCharsets.UTF_8);
        ex.getResponseHeaders().add("Content-Type", "text/html; charset=utf-8");
        ex.sendResponseHeaders(200, page.length);
        try (OutputStream os = ex.getResponseBody()) {
            os.write(page);
        }
    }

    private void handleChat(HttpExchange ex) throws IOException {
        if (!"POST".equalsIgnoreCase(ex.getRequestMethod())) {
            send(ex, 405, "use POST");
            return;
        }
        String input = new String(ex.getRequestBody().readAllBytes(), StandardCharsets.UTF_8).strip();
        String reply;
        synchronized (brain) {
            reply = dispatch(input);
        }
        send(ex, 200, reply);
    }

    /** Same surface as the terminal shell, but returns strings instead of printing. */
    private String dispatch(String input) {
        if (input.isEmpty()) {
            return "";
        }
        if (!input.startsWith(":")) {
            brain.ingest(input); // always keep learning into the n-gram brain
            if (reactor == null) return "cap is still warming up (training on the corpus) -- give it a few more seconds, then try again.";
            return reactorReply(input);
        }
        String[] parts = input.split("\\s+", 2);
        String cmd = parts[0];
        String arg = parts.length > 1 ? parts[1] : "";
        try {
            return switch (cmd) {
                case ":stats" -> brain.stats();
                case ":gen" -> orElse(brain.generate(arg, 40), "(not enough learned yet)");
                case ":recall" -> {
                    EpisodicMemory.Recall r = brain.recall(arg);
                    yield r == null ? "(no memories yet)"
                            : String.format("\"%s\"  (~%.2f)", r.text(), r.similarity());
                }
                case ":teach" -> {
                    String[] tp = arg.split("\\s+", 2);
                    if (tp.length < 2) yield "usage: :teach <label> <text>";
                    brain.teach(tp[0], tp[1]);
                    yield "taught class '" + tp[0] + "'. " + brain.stats();
                }
                case ":classify" -> {
                    Classifier.Result res = brain.classify(arg);
                    yield res == null ? "(nothing taught yet)"
                            : String.format("-> %s  (~%.2f)", res.label(), res.similarity());
                }
                case ":read" -> {
                    if (arg.isEmpty()) yield "usage: :read <path>";
                    Path p = Path.of(arg);
                    if (!Files.exists(p)) yield "no such file: " + p;
                    int[] r = brain.readCorpus(Files.readString(p, StandardCharsets.UTF_8));
                    yield String.format("read %,d words -> %s", r[0], brain.stats());
                }
                case ":save" -> {
                    brain.save(brainFile);
                    yield "saved to " + brainFile;
                }
                case ":why" -> {
                    if (reactor == null) yield "(reactor voice not loaded)";
                    var t = Tokenizer.tokenize(arg);
                    if (t.size() < 2) yield "usage: :why <a few words> (explains the next-word choice)";
                    yield reactor.explain(t.get(t.size() - 2), t.get(t.size() - 1));
                }
                case ":dream" -> {
                    if (reactor == null) yield "(reactor voice not loaded)";
                    int[] ba = reactor.consolidate(4);
                    yield String.format("dreamed: %d regions -> %d substantive (fragments folded)", ba[0], ba[1]);
                }
                case ":field" -> {
                    if (reactor == null) yield "(reactor voice not loaded)";
                    var f = reactor.fieldResonance(8);
                    yield f.isEmpty() ? "(no field yet -- say a few things first)"
                            : "the field is resonating with: " + String.join(", ", f);
                }
                case ":help" -> "commands: :gen :why :field :dream :recall :teach :classify :read :stats :save";
                default -> "unknown command: " + cmd;
            };
        } catch (Exception e) {
            return "error: " + e.getMessage();
        }
    }

    private static String orElse(String s, String fallback) {
        return (s == null || s.isBlank()) ? fallback : s;
    }

    private static void send(HttpExchange ex, int code, String body) throws IOException {
        byte[] b = body.getBytes(StandardCharsets.UTF_8);
        ex.getResponseHeaders().add("Content-Type", "text/plain; charset=utf-8");
        ex.sendResponseHeaders(code, b.length);
        try (OutputStream os = ex.getResponseBody()) {
            os.write(b);
        }
    }

    /** Best-effort list of this machine's LAN IPv4 addresses. */
    private static java.util.List<String> lanAddresses() {
        java.util.List<String> out = new java.util.ArrayList<>();
        try {
            Enumeration<NetworkInterface> nics = NetworkInterface.getNetworkInterfaces();
            while (nics.hasMoreElements()) {
                NetworkInterface nic = nics.nextElement();
                if (!nic.isUp() || nic.isLoopback() || nic.isVirtual()) continue;
                Enumeration<InetAddress> addrs = nic.getInetAddresses();
                while (addrs.hasMoreElements()) {
                    InetAddress a = addrs.nextElement();
                    if (a instanceof java.net.Inet4Address && a.isSiteLocalAddress()) {
                        out.add(a.getHostAddress());
                    }
                }
            }
        } catch (Exception ignored) { }
        return out;
    }

    /** The whole UI: one self-contained CRT-styled page, no external assets. */
    private static final String PAGE = """
        <!doctype html><html><head><meta charset="utf-8">
        <meta name="viewport" content="width=device-width, initial-scale=1">
        <title>Captain</title>
        <style>
          :root{ color-scheme:dark; }
          *{ box-sizing:border-box; }
          body{ margin:0; background:#070b09; color:#cfe;
                font-family:ui-monospace,'Courier New',monospace; height:100dvh;
                display:flex; flex-direction:column; }
          header{ padding:14px 18px; border-bottom:1px solid #0c3b22; background:#081410; }
          header h1{ margin:0; font-size:18px; color:#00ff88; letter-spacing:4px; }
          header p{ margin:5px 0 0; font-size:12px; color:#5a8; }
          header b{ color:#00ff88; }
          #log{ flex:1; overflow-y:auto; padding:18px; display:flex; flex-direction:column; gap:10px; }
          .row{ display:flex; }
          .row.you{ justify-content:flex-end; }
          .bubble{ max-width:80%; padding:10px 14px; border-radius:13px; line-height:1.55;
                   white-space:pre-wrap; font-size:15px; word-wrap:break-word; }
          .you .bubble{ background:#10331f; color:#dfffe9; border-bottom-right-radius:3px; }
          .cap .bubble{ background:#0b1a14; color:#00ff88; border:1px solid #0c3b22;
                        border-bottom-left-radius:3px; }
          .sys{ align-self:center; color:#caa15a; font-size:12px; opacity:.85; }
          form{ display:flex; gap:8px; padding:12px; border-top:1px solid #0c3b22; background:#081410; }
          #in{ flex:1; background:#0a1410; color:#dfffe9; border:1px solid #103a24; border-radius:11px;
               padding:13px 14px; font-family:inherit; font-size:16px; outline:none; }
          #in:focus{ border-color:#0a6; }
          button{ background:#00aa55; color:#04130b; border:none; border-radius:11px; padding:0 22px;
                  font-family:inherit; font-weight:bold; font-size:15px; cursor:pointer; }
          button:active{ background:#00ff88; }
        </style></head><body>
        <header><h1>CAPTAIN</h1>
        <p>you're talking to <b>cap</b> &mdash; every line reshapes its geometry &middot; type :help for commands</p></header>
        <div id="log"></div>
        <form id="f"><input id="in" autocomplete="off" placeholder="say something to cap..." autofocus>
        <button>send</button></form>
        <script>
          const log = document.getElementById('log');
          function add(cls, text){
            const row = document.createElement('div');
            if (cls === 'sys') { row.className = 'sys'; row.textContent = text; }
            else { row.className = 'row ' + cls;
                   const b = document.createElement('div'); b.className = 'bubble'; b.textContent = text;
                   row.appendChild(b); }
            log.appendChild(row); log.scrollTop = log.scrollHeight;
          }
          add('sys','connected to cap. everything you say is learned and reshapes its geometry.');
          document.getElementById('f').addEventListener('submit', async e => {
            e.preventDefault();
            const inp = document.getElementById('in');
            const msg = inp.value.trim(); if(!msg) return;
            add('you', msg); inp.value='';
            try {
              const r = await fetch('/api/chat', {method:'POST', body: msg});
              const t = await r.text();
              add('cap', t || '(...)');
            } catch(err) { add('sys','connection lost: '+err); }
          });
        </script></body></html>
        """;
}
