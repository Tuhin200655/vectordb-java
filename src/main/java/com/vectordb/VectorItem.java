package com.vectordb;

/**
 * Represents a stored vector with its identifier, metadata text, category, and embedding.
 */
public record VectorItem(int id, String metadata, String category, float[] emb) {
}
