package com.vectordb;

import java.util.ArrayList;
import java.util.Collections;
import java.util.Comparator;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.PriorityQueue;
import java.util.Random;
import java.util.Set;

/**
 * Hierarchical Navigable Small World (HNSW) approximate nearest-neighbor graph index.
 */
public class HNSW {
    private static class Node {
        final VectorItem item;
        final int maxLyr;
        final List<List<Integer>> nbrs;

        Node(VectorItem item, int maxLyr) {
            this.item = item;
            this.maxLyr = maxLyr;
            this.nbrs = new ArrayList<>(maxLyr + 1);
            for (int i = 0; i <= maxLyr; i++) {
                this.nbrs.add(new ArrayList<>());
            }
        }
    }

    public record NodeView(int id, String metadata, String category, int maxLyr) {}
    public record EdgeView(int src, int dst, int lyr) {}
    public record GraphInfo(
            int topLayer,
            int nodeCount,
            int[] nodesPerLayer,
            int[] edgesPerLayer,
            List<NodeView> nodes,
            List<EdgeView> edges) {}

    private final Map<Integer, Node> graph = new HashMap<>();
    private final int m;
    private final int m0;
    private final int efBuild;
    private final double mL;
    private int topLayer = -1;
    private int entryPt = -1;
    private final Random rng = new Random(42L);

    public HNSW() {
        this(16, 200);
    }

    public HNSW(int m, int efBuild) {
        this.m = m;
        this.m0 = 2 * m;
        this.efBuild = efBuild;
        this.mL = 1.0 / Math.log(m);
    }

    private int randLevel() {
        double u = Math.max(rng.nextDouble(), 1e-12);
        return (int) Math.floor(-Math.log(u) * mL);
    }

    private List<SearchResult> searchLayer(
            float[] query, int ep, int ef, int layer, DistanceMetric dist) {
        Set<Integer> visited = new HashSet<>();
        PriorityQueue<SearchResult> cands = new PriorityQueue<>();
        PriorityQueue<SearchResult> found = new PriorityQueue<>(Comparator.reverseOrder());

        float d0 = dist.distance(query, graph.get(ep).item.emb());
        visited.add(ep);
        SearchResult start = new SearchResult(d0, ep);
        cands.offer(start);
        found.offer(start);

        while (!cands.isEmpty()) {
            SearchResult curr = cands.poll();
            if (found.size() >= ef && curr.distance() > found.peek().distance()) {
                break;
            }
            Node currNode = graph.get(curr.id());
            if (currNode == null || layer >= currNode.nbrs.size()) {
                continue;
            }
            for (int nid : currNode.nbrs.get(layer)) {
                if (!visited.add(nid) || !graph.containsKey(nid)) {
                    continue;
                }
                float nd = dist.distance(query, graph.get(nid).item.emb());
                if (found.size() < ef || nd < found.peek().distance()) {
                    SearchResult sr = new SearchResult(nd, nid);
                    cands.offer(sr);
                    found.offer(sr);
                    if (found.size() > ef) {
                        found.poll();
                    }
                }
            }
        }

        List<SearchResult> res = new ArrayList<>(found);
        Collections.sort(res);
        return res;
    }

    private List<Integer> selectNbrs(List<SearchResult> cands, int maxM) {
        int limit = Math.min(cands.size(), maxM);
        List<Integer> res = new ArrayList<>(limit);
        for (int i = 0; i < limit; i++) {
            res.add(cands.get(i).id());
        }
        return res;
    }

    public void insert(VectorItem item, DistanceMetric dist) {
        int id = item.id();
        int lvl = randLevel();
        Node newNode = new Node(item, lvl);
        graph.put(id, newNode);

        if (entryPt == -1) {
            entryPt = id;
            topLayer = lvl;
            return;
        }

        int ep = entryPt;
        for (int lc = topLayer; lc > lvl; lc--) {
            Node epNode = graph.get(ep);
            if (epNode != null && lc < epNode.nbrs.size()) {
                List<SearchResult> w = searchLayer(item.emb(), ep, 1, lc, dist);
                if (!w.isEmpty()) {
                    ep = w.get(0).id();
                }
            }
        }

        for (int lc = Math.min(topLayer, lvl); lc >= 0; lc--) {
            List<SearchResult> w = searchLayer(item.emb(), ep, efBuild, lc, dist);
            int maxM = (lc == 0) ? m0 : m;
            List<Integer> sel = selectNbrs(w, maxM);
            newNode.nbrs.set(lc, new ArrayList<>(sel));

            for (int nid : sel) {
                Node nNode = graph.get(nid);
                if (nNode == null) {
                    continue;
                }
                while (nNode.nbrs.size() <= lc) {
                    nNode.nbrs.add(new ArrayList<>());
                }
                List<Integer> conn = nNode.nbrs.get(lc);
                conn.add(id);
                if (conn.size() > maxM) {
                    List<SearchResult> ds = new ArrayList<>(conn.size());
                    for (int c : conn) {
                        Node cNode = graph.get(c);
                        if (cNode != null) {
                            ds.add(new SearchResult(dist.distance(nNode.item.emb(), cNode.item.emb()), c));
                        }
                    }
                    Collections.sort(ds);
                    conn.clear();
                    for (int i = 0; i < maxM && i < ds.size(); i++) {
                        conn.add(ds.get(i).id());
                    }
                }
            }

            if (!w.isEmpty()) {
                ep = w.get(0).id();
            }
        }

        if (lvl > topLayer) {
            topLayer = lvl;
            entryPt = id;
        }
    }

    public List<SearchResult> knn(float[] query, int k, int ef, DistanceMetric dist) {
        if (entryPt == -1 || k <= 0) {
            return List.of();
        }
        int ep = entryPt;
        for (int lc = topLayer; lc > 0; lc--) {
            Node epNode = graph.get(ep);
            if (epNode != null && lc < epNode.nbrs.size()) {
                List<SearchResult> w = searchLayer(query, ep, 1, lc, dist);
                if (!w.isEmpty()) {
                    ep = w.get(0).id();
                }
            }
        }
        List<SearchResult> w = searchLayer(query, ep, Math.max(ef, k), 0, dist);
        if (w.size() > k) {
            return new ArrayList<>(w.subList(0, k));
        }
        return w;
    }

    public void remove(int id) {
        if (!graph.containsKey(id)) {
            return;
        }
        for (Node nd : graph.values()) {
            for (List<Integer> layer : nd.nbrs) {
                layer.removeIf(nid -> nid == id);
            }
        }
        if (entryPt == id) {
            entryPt = -1;
            for (int nid : graph.keySet()) {
                if (nid != id) {
                    entryPt = nid;
                    break;
                }
            }
        }
        graph.remove(id);
    }

    public GraphInfo getInfo() {
        int maxL = Math.max(topLayer + 1, 1);
        int[] nodesPerLayer = new int[maxL];
        int[] edgesPerLayer = new int[maxL];
        List<NodeView> nodes = new ArrayList<>(graph.size());
        List<EdgeView> edges = new ArrayList<>();

        for (Map.Entry<Integer, Node> entry : graph.entrySet()) {
            int id = entry.getKey();
            Node nd = entry.getValue();
            nodes.add(new NodeView(id, nd.item.metadata(), nd.item.category(), nd.maxLyr));
            for (int lc = 0; lc <= nd.maxLyr && lc < maxL; lc++) {
                nodesPerLayer[lc]++;
                if (lc < nd.nbrs.size()) {
                    for (int nid : nd.nbrs.get(lc)) {
                        if (id < nid) {
                            edgesPerLayer[lc]++;
                            edges.add(new EdgeView(id, nid, lc));
                        }
                    }
                }
            }
        }

        return new GraphInfo(topLayer, graph.size(), nodesPerLayer, edgesPerLayer, nodes, edges);
    }

    public int size() {
        return graph.size();
    }
}
