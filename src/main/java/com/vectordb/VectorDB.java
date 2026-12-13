package com.vectordb;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * Thread-safe unified vector database over BruteForce, KDTree, and HNSW (16D demo vectors).
 */
public class VectorDB {
    public record Hit(int id, String meta, String cat, float[] emb, float dist) {}
    public record SearchOut(List<Hit> hits, long us, String algo, String metric) {}
    public record BenchOut(long bfUs, long kdUs, long hnswUs, int n) {}

    private final Map<Integer, VectorItem> store = new HashMap<>();
    private final BruteForce bf = new BruteForce();
    private final KDTree kdt;
    private final HNSW hnsw = new HNSW(16, 200);
    private int nextId = 1;
    public final int dims;

    public VectorDB(int dims) {
        this.dims = dims;
        this.kdt = new KDTree(dims);
    }

    public synchronized int insert(String meta, String cat, float[] emb, DistanceMetric dist) {
        VectorItem v = new VectorItem(nextId++, meta, cat, emb);
        store.put(v.id(), v);
        bf.insert(v);
        kdt.insert(v);
        hnsw.insert(v, dist);
        return v.id();
    }

    public synchronized boolean remove(int id) {
        if (!store.containsKey(id)) {
            return false;
        }
        store.remove(id);
        bf.remove(id);
        hnsw.remove(id);
        kdt.rebuild(new ArrayList<>(store.values()));
        return true;
    }

    public synchronized SearchOut search(float[] q, int k, String metric, String algo) {
        DistanceMetric dfn = DistanceMetric.fromName(metric);
        long t0 = System.nanoTime();

        List<SearchResult> raw;
        if ("bruteforce".equals(algo)) {
            raw = bf.knn(q, k, dfn);
        } else if ("kdtree".equals(algo)) {
            raw = kdt.knn(q, k, dfn);
        } else {
            raw = hnsw.knn(q, k, 50, dfn);
        }

        long us = (System.nanoTime() - t0) / 1_000L;
        List<Hit> hits = new ArrayList<>(raw.size());
        for (SearchResult sr : raw) {
            VectorItem item = store.get(sr.id());
            if (item != null) {
                hits.add(new Hit(sr.id(), item.metadata(), item.category(), item.emb(), sr.distance()));
            }
        }
        return new SearchOut(hits, us, algo, metric);
    }

    public synchronized BenchOut benchmark(float[] q, int k, String metric) {
        DistanceMetric dfn = DistanceMetric.fromName(metric);

        long t0 = System.nanoTime();
        bf.knn(q, k, dfn);
        long bfUs = (System.nanoTime() - t0) / 1_000L;

        long t1 = System.nanoTime();
        kdt.knn(q, k, dfn);
        long kdUs = (System.nanoTime() - t1) / 1_000L;

        long t2 = System.nanoTime();
        hnsw.knn(q, k, 50, dfn);
        long hnswUs = (System.nanoTime() - t2) / 1_000L;

        return new BenchOut(bfUs, kdUs, hnswUs, store.size());
    }

    public synchronized List<VectorItem> all() {
        return new ArrayList<>(store.values());
    }

    public synchronized HNSW.GraphInfo hnswInfo() {
        return hnsw.getInfo();
    }

    public synchronized int size() {
        return store.size();
    }
}
