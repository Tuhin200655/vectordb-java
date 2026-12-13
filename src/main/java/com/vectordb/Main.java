package com.vectordb;

import java.nio.file.Path;

/**
 * Entry point for the Java VectorDB engine and RAG server.
 */
public class Main {
    public static void main(String[] args) throws Exception {
        int port = 8080;
        if (args.length > 0) {
            port = Integer.parseInt(args[0]);
        }

        VectorDB db = new VectorDB(VectorDbServer.DIMS);
        DocumentDB docDB = new DocumentDB();
        OllamaClient ollama = new OllamaClient();

        DemoData.load(db);

        boolean ollamaUp = ollama.isAvailable();
        System.out.println("=== VectorDB Engine (Java) ===");
        System.out.println("http://localhost:" + port);
        System.out.println(db.size() + " demo vectors | " + VectorDbServer.DIMS
                + " dims | HNSW+KD-Tree+BruteForce");
        System.out.println("Ollama: " + (ollamaUp ? "ONLINE" : "OFFLINE (install from ollama.com)"));
        if (ollamaUp) {
            System.out.println("  embed model: " + ollama.embedModel
                    + "  gen model: " + ollama.genModel);
        }

        VectorDbServer server = new VectorDbServer(db, docDB, ollama, Path.of("index.html"));
        server.start(port);
    }
}
