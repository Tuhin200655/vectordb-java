package com.vectordb;

import com.sun.net.httpserver.Headers;
import com.sun.net.httpserver.HttpExchange;
import com.sun.net.httpserver.HttpServer;

import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.InetSocketAddress;
import java.net.URLDecoder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.concurrent.Executors;

/**
 * Embedded HTTP REST server exposing demo vector search, benchmarking, HNSW inspection,
 * document embedding, RAG Q&A, and the static web UI.
 */
public class VectorDbServer {
    public static final int DIMS = 16;

    private final VectorDB db;
    private final DocumentDB docDB;
    private final OllamaClient ollama;
    private final Path indexHtmlPath;
    private HttpServer server;

    public VectorDbServer(VectorDB db, DocumentDB docDB, OllamaClient ollama, Path indexHtmlPath) {
        this.db = db;
        this.docDB = docDB;
        this.ollama = ollama;
        this.indexHtmlPath = indexHtmlPath;
    }

    public int start(int port) throws IOException {
        server = HttpServer.create(new InetSocketAddress("0.0.0.0", port), 0);
        server.setExecutor(Executors.newVirtualThreadPerTaskExecutor());

        server.createContext("/search", this::handleSearch);
        server.createContext("/insert", this::handleInsert);
        server.createContext("/delete/", this::handleDelete);
        server.createContext("/items", this::handleItems);
        server.createContext("/benchmark", this::handleBenchmark);
        server.createContext("/hnsw-info", this::handleHnswInfo);

        server.createContext("/doc/insert", this::handleDocInsert);
        server.createContext("/doc/delete/", this::handleDocDelete);
        server.createContext("/doc/list", this::handleDocList);
        server.createContext("/doc/search", this::handleDocSearch);
        server.createContext("/doc/ask", this::handleDocAsk);

        server.createContext("/status", this::handleStatus);
        server.createContext("/stats", this::handleStats);
        server.createContext("/", this::handleRoot);

        server.start();
        return server.getAddress().getPort();
    }

    public void stop() {
        if (server != null) {
            server.stop(0);
        }
    }

    private void handleSearch(HttpExchange ex) throws IOException {
        if (handleCorsPreflight(ex)) return;
        Map<String, String> params = parseQuery(ex.getRequestURI().getRawQuery());
        float[] q = JsonUtil.parseVec(params.getOrDefault("v", ""));
        if (q.length != DIMS) {
            sendJson(ex, 200, "{\"error\":\"need " + DIMS + "D vector\"}");
            return;
        }
        int k = parseIntOrDefault(params.get("k"), 5);
        String metric = params.getOrDefault("metric", "");
        if (metric.isEmpty()) metric = "cosine";
        String algo = params.getOrDefault("algo", "");
        if (algo.isEmpty()) algo = "hnsw";

        VectorDB.SearchOut out = db.search(q, k, metric, algo);
        StringBuilder sb = new StringBuilder("{\"results\":[");
        for (int i = 0; i < out.hits().size(); i++) {
            if (i > 0) sb.append(',');
            VectorDB.Hit h = out.hits().get(i);
            sb.append("{\"id\":").append(h.id())
              .append(",\"metadata\":").append(JsonUtil.quote(h.meta()))
              .append(",\"category\":").append(JsonUtil.quote(h.cat()))
              .append(",\"distance\":").append(String.format(Locale.ROOT, "%.6f", h.dist()))
              .append(",\"embedding\":").append(JsonUtil.formatVec(h.emb()))
              .append('}');
        }
        sb.append("],\"latencyUs\":").append(out.us())
          .append(",\"algo\":").append(JsonUtil.quote(out.algo()))
          .append(",\"metric\":").append(JsonUtil.quote(out.metric()))
          .append('}');
        sendJson(ex, 200, sb.toString());
    }

    private void handleInsert(HttpExchange ex) throws IOException {
        if (handleCorsPreflight(ex)) return;
        String body = readBody(ex);
        String meta = JsonUtil.extractString(body, "metadata");
        String cat = JsonUtil.extractString(body, "category");
        float[] emb = JsonUtil.extractFloatArray(body, "embedding");
        if (meta.isEmpty() || emb.length != DIMS) {
            sendJson(ex, 200, "{\"error\":\"invalid body\"}");
            return;
        }
        int id = db.insert(meta, cat, emb, DistanceMetric.fromName("cosine"));
        sendJson(ex, 200, "{\"id\":" + id + "}");
    }

    private void handleDelete(HttpExchange ex) throws IOException {
        if (handleCorsPreflight(ex)) return;
        if (!"DELETE".equalsIgnoreCase(ex.getRequestMethod())) {
            sendJson(ex, 405, "{\"error\":\"method not allowed\"}");
            return;
        }
        Integer id = parseTrailingId(ex.getRequestURI().getPath(), "/delete/");
        if (id == null) {
            sendJson(ex, 404, "{\"error\":\"not found\"}");
            return;
        }
        boolean ok = db.remove(id);
        sendJson(ex, 200, "{\"ok\":" + ok + "}");
    }

    private void handleItems(HttpExchange ex) throws IOException {
        if (handleCorsPreflight(ex)) return;
        List<VectorItem> items = db.all();
        StringBuilder sb = new StringBuilder("[");
        for (int i = 0; i < items.size(); i++) {
            if (i > 0) sb.append(',');
            VectorItem v = items.get(i);
            sb.append("{\"id\":").append(v.id())
              .append(",\"metadata\":").append(JsonUtil.quote(v.metadata()))
              .append(",\"category\":").append(JsonUtil.quote(v.category()))
              .append(",\"embedding\":").append(JsonUtil.formatVec(v.emb()))
              .append('}');
        }
        sb.append(']');
        sendJson(ex, 200, sb.toString());
    }

    private void handleBenchmark(HttpExchange ex) throws IOException {
        if (handleCorsPreflight(ex)) return;
        Map<String, String> params = parseQuery(ex.getRequestURI().getRawQuery());
        float[] q = JsonUtil.parseVec(params.getOrDefault("v", ""));
        if (q.length != DIMS) {
            sendJson(ex, 200, "{\"error\":\"need " + DIMS + "D vector\"}");
            return;
        }
        int k = parseIntOrDefault(params.get("k"), 5);
        String metric = params.getOrDefault("metric", "");
        if (metric.isEmpty()) metric = "cosine";
        VectorDB.BenchOut b = db.benchmark(q, k, metric);
        String json = "{\"bruteforceUs\":" + b.bfUs()
                + ",\"kdtreeUs\":" + b.kdUs()
                + ",\"hnswUs\":" + b.hnswUs()
                + ",\"itemCount\":" + b.n() + "}";
        sendJson(ex, 200, json);
    }

    private void handleHnswInfo(HttpExchange ex) throws IOException {
        if (handleCorsPreflight(ex)) return;
        HNSW.GraphInfo gi = db.hnswInfo();
        StringBuilder sb = new StringBuilder();
        sb.append("{\"topLayer\":").append(gi.topLayer())
          .append(",\"nodeCount\":").append(gi.nodeCount())
          .append(",\"nodesPerLayer\":[");
        for (int i = 0; i < gi.nodesPerLayer().length; i++) {
            if (i > 0) sb.append(',');
            sb.append(gi.nodesPerLayer()[i]);
        }
        sb.append("],\"edgesPerLayer\":[");
        for (int i = 0; i < gi.edgesPerLayer().length; i++) {
            if (i > 0) sb.append(',');
            sb.append(gi.edgesPerLayer()[i]);
        }
        sb.append("],\"nodes\":[");
        for (int i = 0; i < gi.nodes().size(); i++) {
            if (i > 0) sb.append(',');
            HNSW.NodeView n = gi.nodes().get(i);
            sb.append("{\"id\":").append(n.id())
              .append(",\"metadata\":").append(JsonUtil.quote(n.metadata()))
              .append(",\"category\":").append(JsonUtil.quote(n.category()))
              .append(",\"maxLyr\":").append(n.maxLyr())
              .append('}');
        }
        sb.append("],\"edges\":[");
        for (int i = 0; i < gi.edges().size(); i++) {
            if (i > 0) sb.append(',');
            HNSW.EdgeView e = gi.edges().get(i);
            sb.append("{\"src\":").append(e.src())
              .append(",\"dst\":").append(e.dst())
              .append(",\"lyr\":").append(e.lyr())
              .append('}');
        }
        sb.append("]}");
        sendJson(ex, 200, sb.toString());
    }

    private void handleDocInsert(HttpExchange ex) throws IOException {
        if (handleCorsPreflight(ex)) return;
        String body = readBody(ex);
        String title = JsonUtil.extractString(body, "title");
        String text = JsonUtil.extractString(body, "text");
        if (title.isEmpty() || text.isEmpty()) {
            sendJson(ex, 200, "{\"error\":\"need title and text\"}");
            return;
        }

        List<String> chunks = TextChunker.chunkText(text, 250, 30);
        List<Integer> ids = new ArrayList<>(chunks.size());

        for (int i = 0; i < chunks.size(); i++) {
            float[] emb = ollama.embed(chunks.get(i));
            if (emb.length == 0) {
                sendJson(ex, 200,
                        "{\"error\":\"Ollama unavailable. "
                        + "Install from https://ollama.com then run: "
                        + "ollama pull nomic-embed-text && ollama pull llama3.2\"}");
                return;
            }
            String chunkTitle = chunks.size() > 1
                    ? title + " [" + (i + 1) + "/" + chunks.size() + "]"
                    : title;
            ids.add(docDB.insert(chunkTitle, chunks.get(i), emb));
        }

        StringBuilder sb = new StringBuilder("{\"ids\":[");
        for (int i = 0; i < ids.size(); i++) {
            if (i > 0) sb.append(',');
            sb.append(ids.get(i));
        }
        sb.append("],\"chunks\":").append(chunks.size())
          .append(",\"dims\":").append(docDB.getDims())
          .append('}');
        sendJson(ex, 200, sb.toString());
    }

    private void handleDocDelete(HttpExchange ex) throws IOException {
        if (handleCorsPreflight(ex)) return;
        if (!"DELETE".equalsIgnoreCase(ex.getRequestMethod())) {
            sendJson(ex, 405, "{\"error\":\"method not allowed\"}");
            return;
        }
        Integer id = parseTrailingId(ex.getRequestURI().getPath(), "/doc/delete/");
        if (id == null) {
            sendJson(ex, 404, "{\"error\":\"not found\"}");
            return;
        }
        boolean ok = docDB.remove(id);
        sendJson(ex, 200, "{\"ok\":" + ok + "}");
    }

    private void handleDocList(HttpExchange ex) throws IOException {
        if (handleCorsPreflight(ex)) return;
        List<DocumentDB.DocItem> docs = docDB.all();
        StringBuilder sb = new StringBuilder("[");
        for (int i = 0; i < docs.size(); i++) {
            if (i > 0) sb.append(',');
            DocumentDB.DocItem d = docs.get(i);
            String rawText = d.text();
            String preview = rawText.length() > 120 ? rawText.substring(0, 120) + "…" : rawText;
            int words = countSpaces(rawText) + 1;
            sb.append("{\"id\":").append(d.id())
              .append(",\"title\":").append(JsonUtil.quote(d.title()))
              .append(",\"preview\":").append(JsonUtil.quote(preview))
              .append(",\"words\":").append(words)
              .append('}');
        }
        sb.append(']');
        sendJson(ex, 200, sb.toString());
    }

    private void handleDocSearch(HttpExchange ex) throws IOException {
        if (handleCorsPreflight(ex)) return;
        String body = readBody(ex);
        String question = JsonUtil.extractString(body, "question");
        int k = JsonUtil.extractInt(body, "k", 3);
        if (question.isEmpty()) {
            sendJson(ex, 200, "{\"error\":\"need question\"}");
            return;
        }
        float[] qEmb = ollama.embed(question);
        if (qEmb.length == 0) {
            sendJson(ex, 200, "{\"error\":\"Ollama unavailable\"}");
            return;
        }
        List<DocumentDB.DocHit> hits = docDB.search(qEmb, k);
        StringBuilder sb = new StringBuilder("{\"contexts\":[");
        for (int i = 0; i < hits.size(); i++) {
            if (i > 0) sb.append(',');
            DocumentDB.DocHit hit = hits.get(i);
            sb.append("{\"id\":").append(hit.item().id())
              .append(",\"title\":").append(JsonUtil.quote(hit.item().title()))
              .append(",\"distance\":").append(String.format(Locale.ROOT, "%.4f", hit.distance()))
              .append('}');
        }
        sb.append("]}");
        sendJson(ex, 200, sb.toString());
    }

    private void handleDocAsk(HttpExchange ex) throws IOException {
        if (handleCorsPreflight(ex)) return;
        String body = readBody(ex);
        String question = JsonUtil.extractString(body, "question");
        int k = JsonUtil.extractInt(body, "k", 3);
        if (question.isEmpty()) {
            sendJson(ex, 200, "{\"error\":\"need question\"}");
            return;
        }

        float[] qEmb = ollama.embed(question);
        if (qEmb.length == 0) {
            sendJson(ex, 200, "{\"error\":\"Ollama unavailable\"}");
            return;
        }

        List<DocumentDB.DocHit> hits = docDB.search(qEmb, k);
        StringBuilder ctx = new StringBuilder();
        for (int i = 0; i < hits.size(); i++) {
            DocumentDB.DocHit hit = hits.get(i);
            ctx.append('[').append(i + 1).append("] ").append(hit.item().title()).append(":\n")
               .append(hit.item().text()).append("\n\n");
        }

        String prompt =
                "You are a helpful assistant. Answer the user's question directly. "
                + "Use the provided context if it contains relevant information. "
                + "If it doesn't, just use your own general knowledge. "
                + "IMPORTANT: Do NOT mention the 'context', 'provided text', or say things like 'the context doesn't mention'. "
                + "Just answer the question naturally.\n\n"
                + "Context:\n" + ctx
                + "Question: " + question + "\n\n"
                + "Answer:";

        String answer = ollama.generate(prompt);

        StringBuilder sb = new StringBuilder();
        sb.append("{\"answer\":").append(JsonUtil.quote(answer))
          .append(",\"model\":").append(JsonUtil.quote(ollama.genModel))
          .append(",\"contexts\":[");
        for (int i = 0; i < hits.size(); i++) {
            if (i > 0) sb.append(',');
            DocumentDB.DocHit hit = hits.get(i);
            sb.append("{\"id\":").append(hit.item().id())
              .append(",\"title\":").append(JsonUtil.quote(hit.item().title()))
              .append(",\"text\":").append(JsonUtil.quote(hit.item().text()))
              .append(",\"distance\":").append(String.format(Locale.ROOT, "%.4f", hit.distance()))
              .append('}');
        }
        sb.append("],\"docCount\":").append(docDB.size()).append('}');
        sendJson(ex, 200, sb.toString());
    }

    private void handleStatus(HttpExchange ex) throws IOException {
        if (handleCorsPreflight(ex)) return;
        boolean up = ollama.isAvailable();
        String json = "{\"ollamaAvailable\":" + up
                + ",\"embedModel\":" + JsonUtil.quote(ollama.embedModel)
                + ",\"genModel\":" + JsonUtil.quote(ollama.genModel)
                + ",\"docCount\":" + docDB.size()
                + ",\"docDims\":" + docDB.getDims()
                + ",\"demoDims\":" + DIMS
                + ",\"demoCount\":" + db.size() + "}";
        sendJson(ex, 200, json);
    }

    private void handleStats(HttpExchange ex) throws IOException {
        if (handleCorsPreflight(ex)) return;
        String json = "{\"count\":" + db.size()
                + ",\"dims\":" + DIMS
                + ",\"algorithms\":[\"bruteforce\",\"kdtree\",\"hnsw\"]"
                + ",\"metrics\":[\"euclidean\",\"cosine\",\"manhattan\"]}";
        sendJson(ex, 200, json);
    }

    private void handleRoot(HttpExchange ex) throws IOException {
        if (handleCorsPreflight(ex)) return;
        String path = ex.getRequestURI().getPath();
        if (!"/".equals(path)) {
            sendBytes(ex, 404, "text/plain; charset=utf-8", "Not Found".getBytes(StandardCharsets.UTF_8));
            return;
        }
        if (!Files.exists(indexHtmlPath)) {
            sendBytes(ex, 404, "text/plain; charset=utf-8", "index.html not found".getBytes(StandardCharsets.UTF_8));
            return;
        }
        byte[] bytes = Files.readAllBytes(indexHtmlPath);
        sendBytes(ex, 200, "text/html; charset=utf-8", bytes);
    }

    private static boolean handleCorsPreflight(HttpExchange ex) throws IOException {
        addCorsHeaders(ex.getResponseHeaders());
        if ("OPTIONS".equalsIgnoreCase(ex.getRequestMethod())) {
            ex.sendResponseHeaders(204, -1);
            ex.close();
            return true;
        }
        return false;
    }

    private static void addCorsHeaders(Headers headers) {
        headers.set("Access-Control-Allow-Origin", "*");
        headers.set("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS");
        headers.set("Access-Control-Allow-Headers", "Content-Type");
    }

    private static void sendJson(HttpExchange ex, int status, String json) throws IOException {
        sendBytes(ex, status, "application/json; charset=utf-8", json.getBytes(StandardCharsets.UTF_8));
    }

    private static void sendBytes(HttpExchange ex, int status, String contentType, byte[] data) throws IOException {
        addCorsHeaders(ex.getResponseHeaders());
        ex.getResponseHeaders().set("Content-Type", contentType);
        ex.sendResponseHeaders(status, data.length);
        try (OutputStream os = ex.getResponseBody()) {
            os.write(data);
        }
    }

    private static String readBody(HttpExchange ex) throws IOException {
        try (InputStream is = ex.getRequestBody()) {
            return new String(is.readAllBytes(), StandardCharsets.UTF_8);
        }
    }

    private static Map<String, String> parseQuery(String rawQuery) {
        Map<String, String> map = new HashMap<>();
        if (rawQuery == null || rawQuery.isEmpty()) {
            return map;
        }
        for (String pair : rawQuery.split("&")) {
            int idx = pair.indexOf('=');
            if (idx > 0) {
                String k = URLDecoder.decode(pair.substring(0, idx), StandardCharsets.UTF_8);
                String v = URLDecoder.decode(pair.substring(idx + 1), StandardCharsets.UTF_8);
                map.put(k, v);
            }
        }
        return map;
    }

    private static int parseIntOrDefault(String value, int def) {
        if (value == null || value.isEmpty()) {
            return def;
        }
        try {
            return Integer.parseInt(value);
        } catch (NumberFormatException e) {
            return def;
        }
    }

    private static Integer parseTrailingId(String path, String prefix) {
        if (path == null || !path.startsWith(prefix)) {
            return null;
        }
        String tail = path.substring(prefix.length());
        try {
            return Integer.parseInt(tail);
        } catch (NumberFormatException e) {
            return null;
        }
    }

    private static int countSpaces(String s) {
        int count = 0;
        for (int i = 0; i < s.length(); i++) {
            if (s.charAt(i) == ' ') {
                count++;
            }
        }
        return count;
    }
}
