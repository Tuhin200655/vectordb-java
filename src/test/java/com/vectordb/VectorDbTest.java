package com.vectordb;

import com.sun.net.httpserver.HttpServer;

import java.io.OutputStream;
import java.net.InetSocketAddress;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.charset.StandardCharsets;
import java.nio.file.Path;
import java.util.List;

/**
 * Self-contained unit and HTTP integration tests for the VectorDB engine and REST server.
 */
public class VectorDbTest {
    private static int passed = 0;

    private static void check(boolean cond, String msg) {
        if (!cond) {
            throw new AssertionError("FAILED: " + msg);
        }
        passed++;
    }

    private static void checkClose(float actual, float expected, float eps, String msg) {
        if (Math.abs(actual - expected) > eps) {
            throw new AssertionError("FAILED: " + msg + " (expected " + expected + ", got " + actual + ")");
        }
        passed++;
    }

    public static void main(String[] args) throws Exception {
        testDistanceMetrics();
        testTextChunker();
        testJsonUtil();
        testSearchAlgorithmsAndDelete();
        testDocumentDb();
        testHttpServerAndRagPipeline();

        System.out.println("ALL TESTS PASSED (" + passed + " assertions)");
    }

    private static void testDistanceMetrics() {
        float[] a = {1f, 0f, 0f};
        float[] b = {0f, 1f, 0f};
        float[] z = {0f, 0f, 0f};

        checkClose(DistanceMetric.euclidean(a, b), (float) Math.sqrt(2.0), 1e-5f, "euclidean");
        checkClose(DistanceMetric.manhattan(a, b), 2.0f, 1e-5f, "manhattan");
        checkClose(DistanceMetric.cosine(a, a), 0.0f, 1e-5f, "cosine identical");
        checkClose(DistanceMetric.cosine(a, b), 1.0f, 1e-5f, "cosine orthogonal");
        checkClose(DistanceMetric.cosine(a, z), 1.0f, 1e-5f, "cosine zero vector");
    }

    private static void testTextChunker() {
        List<String> shortChunks = TextChunker.chunkText("hello world", 250, 30);
        check(shortChunks.size() == 1 && shortChunks.get(0).equals("hello world"), "short text single chunk");

        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < 500; i++) {
            if (i > 0) sb.append(' ');
            sb.append("w").append(i);
        }
        List<String> chunks = TextChunker.chunkText(sb.toString(), 250, 30);
        check(chunks.size() == 3, "500 words -> 3 overlapping chunks (250/30)");
        check(chunks.get(1).startsWith("w220 "), "second chunk overlaps by 30 words");
    }

    private static void testJsonUtil() {
        String raw = "Hello \"World\"\nLine2\\slash";
        String quoted = JsonUtil.quote(raw);
        String body = "{\"text\":" + quoted + ",\"k\":7,\"emb\":[0.5,-1.25,3.0]}";
        check(JsonUtil.extractString(body, "text").equals(raw), "JSON string round-trip");
        check(JsonUtil.extractInt(body, "k", 0) == 7, "JSON int parse");
        float[] emb = JsonUtil.extractFloatArray(body, "emb");
        check(emb.length == 3, "JSON float array length");
        checkClose(emb[1], -1.25f, 1e-5f, "JSON float array value");
    }

    private static void testSearchAlgorithmsAndDelete() {
        VectorDB db = new VectorDB(16);
        DemoData.load(db);
        check(db.size() == 20, "20 demo vectors loaded");

        float[] csQuery = {0.9f,0.85f,0.72f,0.68f,0.12f,0.08f,0.15f,0.10f,0.05f,0.08f,0.06f,0.09f,0.07f,0.11f,0.08f,0.06f};
        for (String algo : List.of("bruteforce", "kdtree", "hnsw")) {
            VectorDB.SearchOut out = db.search(csQuery, 3, "cosine", algo);
            check(out.hits().size() == 3, algo + " returns 3 hits");
            check("cs".equals(out.hits().get(0).cat()), algo + " top hit is CS");
            checkClose(out.hits().get(0).dist(), 0.0f, 1e-4f, algo + " exact match distance ~0");
        }

        HNSW.GraphInfo gi = db.hnswInfo();
        check(gi.nodeCount() == 20, "HNSW graph has 20 nodes");
        check(gi.topLayer() >= 0, "HNSW topLayer >= 0");

        int newId = db.insert("Custom CS Item", "cs", csQuery, DistanceMetric.fromName("cosine"));
        check(db.size() == 21, "size after insert");
        check(db.remove(newId), "remove inserted item");
        check(db.size() == 20, "size after remove");
    }

    private static void testDocumentDb() {
        DocumentDB docDB = new DocumentDB();
        int id1 = docDB.insert("Doc1", "first doc", new float[]{1f, 0f, 0f});
        docDB.insert("Doc2", "second doc", new float[]{0f, 1f, 0f});
        check(docDB.size() == 2 && docDB.getDims() == 3, "DocumentDB insert & dims");

        List<DocumentDB.DocHit> hits = docDB.search(new float[]{1f, 0f, 0f}, 2, 0.5f);
        check(hits.size() == 1 && hits.get(0).item().id() == id1, "DocumentDB maxDist filter");
        check(docDB.remove(id1) && docDB.size() == 1, "DocumentDB remove");
    }

    private static void testHttpServerAndRagPipeline() throws Exception {
        // Mock Ollama server
        HttpServer mockOllama = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
        mockOllama.createContext("/api/tags", ex -> {
            byte[] b = "{\"models\":[]}".getBytes(StandardCharsets.UTF_8);
            ex.sendResponseHeaders(200, b.length);
            try (OutputStream os = ex.getResponseBody()) { os.write(b); }
        });
        mockOllama.createContext("/api/embeddings", ex -> {
            byte[] b = "{\"embedding\":[0.9,0.1,0.0,0.0]}".getBytes(StandardCharsets.UTF_8);
            ex.sendResponseHeaders(200, b.length);
            try (OutputStream os = ex.getResponseBody()) { os.write(b); }
        });
        mockOllama.createContext("/api/generate", ex -> {
            byte[] b = "{\"response\":\"Mocked RAG Answer\"}".getBytes(StandardCharsets.UTF_8);
            ex.sendResponseHeaders(200, b.length);
            try (OutputStream os = ex.getResponseBody()) { os.write(b); }
        });
        mockOllama.start();
        int ollamaPort = mockOllama.getAddress().getPort();

        VectorDB db = new VectorDB(VectorDbServer.DIMS);
        DemoData.load(db);
        DocumentDB docDB = new DocumentDB();
        OllamaClient ollama = new OllamaClient("127.0.0.1", ollamaPort);

        VectorDbServer server = new VectorDbServer(db, docDB, ollama, Path.of("index.html"));
        int port = server.start(0);
        HttpClient client = HttpClient.newHttpClient();
        String base = "http://127.0.0.1:" + port;

        try {
            // GET /
            HttpResponse<String> rootRes = client.send(
                    HttpRequest.newBuilder(URI.create(base + "/")).GET().build(),
                    HttpResponse.BodyHandlers.ofString());
            check(rootRes.statusCode() == 200 && rootRes.body().contains("VectorDB"), "GET / serves index.html");

            // GET /status
            HttpResponse<String> statusRes = client.send(
                    HttpRequest.newBuilder(URI.create(base + "/status")).GET().build(),
                    HttpResponse.BodyHandlers.ofString());
            check(statusRes.statusCode() == 200 && statusRes.body().contains("\"ollamaAvailable\":true"), "GET /status");

            // GET /stats
            HttpResponse<String> statsRes = client.send(
                    HttpRequest.newBuilder(URI.create(base + "/stats")).GET().build(),
                    HttpResponse.BodyHandlers.ofString());
            check(statsRes.statusCode() == 200 && statsRes.body().contains("\"count\":20"), "GET /stats");

            // GET /search
            HttpResponse<String> searchRes = client.send(
                    HttpRequest.newBuilder(URI.create(base + "/search?v=0.9,0.8,0.7,0.6,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1&k=3&metric=cosine&algo=hnsw")).GET().build(),
                    HttpResponse.BodyHandlers.ofString());
            check(searchRes.statusCode() == 200 && searchRes.body().contains("\"results\":"), "GET /search");

            // GET /benchmark
            HttpResponse<String> benchRes = client.send(
                    HttpRequest.newBuilder(URI.create(base + "/benchmark?v=0.9,0.8,0.7,0.6,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1&k=3&metric=cosine")).GET().build(),
                    HttpResponse.BodyHandlers.ofString());
            check(benchRes.statusCode() == 200 && benchRes.body().contains("\"hnswUs\":"), "GET /benchmark");

            // POST /insert + DELETE /delete/{id}
            String insertBody = "{\"metadata\":\"TestVec\",\"category\":\"cs\",\"embedding\":[0.9,0.8,0.7,0.6,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1]}";
            HttpResponse<String> insRes = client.send(
                    HttpRequest.newBuilder(URI.create(base + "/insert"))
                            .header("Content-Type", "application/json")
                            .POST(HttpRequest.BodyPublishers.ofString(insertBody))
                            .build(),
                    HttpResponse.BodyHandlers.ofString());
            int insertedId = JsonUtil.extractInt(insRes.body(), "id", -1);
            check(insertedId > 20, "POST /insert returns new id");

            HttpResponse<String> delRes = client.send(
                    HttpRequest.newBuilder(URI.create(base + "/delete/" + insertedId)).DELETE().build(),
                    HttpResponse.BodyHandlers.ofString());
            check(delRes.body().contains("\"ok\":true"), "DELETE /delete/{id}");

            // POST /doc/insert, GET /doc/list, POST /doc/search, POST /doc/ask, DELETE /doc/delete/{id}
            HttpResponse<String> docIns = client.send(
                    HttpRequest.newBuilder(URI.create(base + "/doc/insert"))
                            .header("Content-Type", "application/json")
                            .POST(HttpRequest.BodyPublishers.ofString("{\"title\":\"Java Notes\",\"text\":\"Java uses virtual threads.\"}"))
                            .build(),
                    HttpResponse.BodyHandlers.ofString());
            check(docIns.body().contains("\"dims\":4"), "POST /doc/insert");

            HttpResponse<String> docList = client.send(
                    HttpRequest.newBuilder(URI.create(base + "/doc/list")).GET().build(),
                    HttpResponse.BodyHandlers.ofString());
            check(docList.body().contains("Java Notes"), "GET /doc/list");

            HttpResponse<String> docSearch = client.send(
                    HttpRequest.newBuilder(URI.create(base + "/doc/search"))
                            .header("Content-Type", "application/json")
                            .POST(HttpRequest.BodyPublishers.ofString("{\"question\":\"virtual threads\",\"k\":3}"))
                            .build(),
                    HttpResponse.BodyHandlers.ofString());
            check(docSearch.body().contains("Java Notes"), "POST /doc/search");

            HttpResponse<String> docAsk = client.send(
                    HttpRequest.newBuilder(URI.create(base + "/doc/ask"))
                            .header("Content-Type", "application/json")
                            .POST(HttpRequest.BodyPublishers.ofString("{\"question\":\"What does Java use?\",\"k\":3}"))
                            .build(),
                    HttpResponse.BodyHandlers.ofString());
            check(docAsk.body().contains("Mocked RAG Answer"), "POST /doc/ask");

            HttpResponse<String> docDel = client.send(
                    HttpRequest.newBuilder(URI.create(base + "/doc/delete/1")).DELETE().build(),
                    HttpResponse.BodyHandlers.ofString());
            check(docDel.body().contains("\"ok\":true"), "DELETE /doc/delete/1");
        } finally {
            server.stop();
            mockOllama.stop(0);
        }
    }
}
