package com.vectordb;

/**
 * Represents a nearest-neighbor search result pairing distance with item ID.
 */
public record SearchResult(float distance, int id) implements Comparable<SearchResult> {
    @Override
    public int compareTo(SearchResult other) {
        int cmp = Float.compare(this.distance, other.distance);
        return cmp != 0 ? cmp : Integer.compare(this.id, other.id);
    }
}
