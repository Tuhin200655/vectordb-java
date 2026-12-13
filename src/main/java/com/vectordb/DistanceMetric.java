package com.vectordb;

/**
 * Distance metric function and built-in implementations (Euclidean, Cosine, Manhattan).
 */
@FunctionalInterface
public interface DistanceMetric {
    float distance(float[] a, float[] b);

    static float euclidean(float[] a, float[] b) {
        float sum = 0f;
        for (int i = 0; i < a.length; i++) {
            float d = a[i] - b[i];
            sum += d * d;
        }
        return (float) Math.sqrt(sum);
    }

    static float cosine(float[] a, float[] b) {
        float dot = 0f, na = 0f, nb = 0f;
        for (int i = 0; i < a.length; i++) {
            dot += a[i] * b[i];
            na += a[i] * a[i];
            nb += b[i] * b[i];
        }
        if (na < 1e-9f || nb < 1e-9f) {
            return 1.0f;
        }
        return 1.0f - dot / (float) (Math.sqrt(na) * Math.sqrt(nb));
    }

    static float manhattan(float[] a, float[] b) {
        float sum = 0f;
        for (int i = 0; i < a.length; i++) {
            sum += Math.abs(a[i] - b[i]);
        }
        return sum;
    }

    static DistanceMetric fromName(String name) {
        if ("cosine".equals(name)) {
            return DistanceMetric::cosine;
        }
        if ("manhattan".equals(name)) {
            return DistanceMetric::manhattan;
        }
        return DistanceMetric::euclidean;
    }
}
