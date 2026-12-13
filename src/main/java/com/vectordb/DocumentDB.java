package com.vectordb;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * Thread-safe document store backed by HNSW (and BruteForce fallback for small sets)
 * over real Ollama embeddings.
 */
public class DocumentDB {
    public record DocItem(int id, String title, String text, float[] emb) {}
    public record DocHit(float distance, DocItem item) {}

    private final Map<Integer, DocItem> store = new HashMap<>();
    private final HNSW hnsw = new HNSW(16, 200);
    private final BruteForce bf = new BruteForce();
    private int nextId = 1;
    private int dims = 0;

    public synchronized int insert(String title, String text, float[] emb) {
        if (dims == 0) {
            dims = emb.length;
        }
        DocItem item = new DocItem(nextId++, title, text, emb);
        store.put(item.id(), item);
        VectorItem vi = new VectorItem(item.id(), title, "doc", emb);
        hnsw.insert(vi, DistanceMetric::cosine);
        bf.insert(vi);
        return item.id();
    }

    public List<DocHit> search(float[] q, int k) {
        return search(q, k, 0.7f);
    }

    public synchronized List<DocHit> search(float[] q, int k, float maxDist) {
        if (store.isEmpty()) {
            return List.of();
        }
        List<SearchResult> raw = (store.size() < 10)
                ? bf.knn(q, k, DistanceMetric::cosine)
                : hnsw.knn(q, k, 50, DistanceMetric::cosine);

        List<DocHit> out = new ArrayList<>();
        for (SearchResult sr : raw) {
            DocItem item = store.get(sr.id());
            if (item != null && sr.distance() <= maxDist) {
                out.add(new DocHit(sr.distance(), item));
            }
        }
        return out;
    }

    public synchronized boolean remove(int id) {
        if (!store.containsKey(id)) {
            return false;
        }
        store.remove(id);
        hnsw.remove(id);
        bf.remove(id);
        return true;
    }

    public synchronized List<DocItem> all() {
        return new ArrayList<>(store.values());
    }

    public synchronized int size() {
        return store.size();
    }

    public synchronized int getDims() {
        return dims;
    }
}
