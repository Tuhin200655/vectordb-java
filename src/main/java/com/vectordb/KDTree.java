package com.vectordb;

import java.util.ArrayList;
import java.util.Collections;
import java.util.Comparator;
import java.util.List;
import java.util.PriorityQueue;

/**
 * K-Dimensional Tree for spatial partitioning and K-NN search.
 */
public class KDTree {
    private static class Node {
        final VectorItem item;
        Node left;
        Node right;

        Node(VectorItem item) {
            this.item = item;
        }
    }

    private Node root;
    private final int dims;

    public KDTree(int dims) {
        this.dims = dims;
    }

    public void insert(VectorItem item) {
        root = insertNode(root, item, 0);
    }

    private Node insertNode(Node node, VectorItem item, int depth) {
        if (node == null) {
            return new Node(item);
        }
        int axis = depth % dims;
        if (item.emb()[axis] < node.item.emb()[axis]) {
            node.left = insertNode(node.left, item, depth + 1);
        } else {
            node.right = insertNode(node.right, item, depth + 1);
        }
        return node;
    }

    public List<SearchResult> knn(float[] query, int k, DistanceMetric dist) {
        if (k <= 0 || root == null) {
            return List.of();
        }
        PriorityQueue<SearchResult> maxHeap = new PriorityQueue<>(Comparator.reverseOrder());
        searchNode(root, query, k, 0, dist, maxHeap);
        List<SearchResult> results = new ArrayList<>(maxHeap);
        Collections.sort(results);
        return results;
    }

    private void searchNode(
            Node node,
            float[] query,
            int k,
            int depth,
            DistanceMetric dist,
            PriorityQueue<SearchResult> maxHeap) {
        if (node == null) {
            return;
        }
        float d = dist.distance(query, node.item.emb());
        if (maxHeap.size() < k || d < maxHeap.peek().distance()) {
            maxHeap.offer(new SearchResult(d, node.item.id()));
            if (maxHeap.size() > k) {
                maxHeap.poll();
            }
        }
        int axis = depth % dims;
        float diff = query[axis] - node.item.emb()[axis];
        Node closer = diff < 0 ? node.left : node.right;
        Node farther = diff < 0 ? node.right : node.left;

        searchNode(closer, query, k, depth + 1, dist, maxHeap);
        if (maxHeap.size() < k || Math.abs(diff) < maxHeap.peek().distance()) {
            searchNode(farther, query, k, depth + 1, dist, maxHeap);
        }
    }

    public void rebuild(List<VectorItem> items) {
        root = null;
        for (VectorItem item : items) {
            insert(item);
        }
    }
}
