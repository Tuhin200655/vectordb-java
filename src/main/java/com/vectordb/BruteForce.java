package com.vectordb;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

/**
 * Exact linear-scan K-NN search index.
 */
public class BruteForce {
    private final List<VectorItem> items = new ArrayList<>();

    public void insert(VectorItem item) {
        items.add(item);
    }

    public List<SearchResult> knn(float[] query, int k, DistanceMetric dist) {
        List<SearchResult> results = new ArrayList<>(items.size());
        for (VectorItem v : items) {
            results.add(new SearchResult(dist.distance(query, v.emb()), v.id()));
        }
        Collections.sort(results);
        if (results.size() > k) {
            return new ArrayList<>(results.subList(0, k));
        }
        return results;
    }

    public void remove(int id) {
        items.removeIf(v -> v.id() == id);
    }
}
