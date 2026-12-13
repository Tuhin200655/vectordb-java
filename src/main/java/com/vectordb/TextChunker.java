package com.vectordb;

import java.util.ArrayList;
import java.util.List;

/**
 * Splits long documents into overlapping word chunks for embedding.
 */
public final class TextChunker {
    private TextChunker() {}

    public static List<String> chunkText(String text) {
        return chunkText(text, 250, 30);
    }

    public static List<String> chunkText(String text, int chunkWords, int overlapWords) {
        if (text == null) {
            return List.of();
        }
        String trimmed = text.trim();
        if (trimmed.isEmpty()) {
            return List.of();
        }
        String[] words = trimmed.split("\\s+");
        if (words.length <= chunkWords) {
            return List.of(text);
        }

        List<String> chunks = new ArrayList<>();
        int step = Math.max(1, chunkWords - overlapWords);
        for (int i = 0; i < words.length; i += step) {
            int end = Math.min(i + chunkWords, words.length);
            StringBuilder sb = new StringBuilder();
            for (int j = i; j < end; j++) {
                if (j > i) {
                    sb.append(' ');
                }
                sb.append(words[j]);
            }
            chunks.add(sb.toString());
            if (end == words.length) {
                break;
            }
        }
        return chunks;
    }
}
